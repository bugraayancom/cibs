//! İngilizce yazıyla söylenen sayıları rakama çevirir: "nineteen eighty-four"
//! → "1984", "three hundred and fifty" → "350", "two point five million" →
//! "2.5 million". Tanıma modeli aynı konuşmada kimini rakamla, kimini yazıyla
//! verir; çeviri modeli yazıyla olanları bozar, denetim de yılı iki ayrı sayı
//! sanır.
//!
//! Kurallar İngilizce sayı söyleyişinden gelir. Tek başına 10'dan küçük sayı,
//! kesir ("two thirds"), deyim ("at one point", "hundreds of") ve iki türlü
//! okunabilen öbek ("three fifty") yazıldığı gibi kalır.

use std::sync::LazyLock;

use regex::Regex;

use super::numex::re;

const UNITS: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];
const TEENS: [&str; 10] = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 8] = [
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const DECADES: [&str; 8] = [
    "twenties",
    "thirties",
    "forties",
    "fifties",
    "sixties",
    "seventies",
    "eighties",
    "nineties",
];
const ORDINAL_UNITS: [&str; 10] = [
    "", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
];
const ORDINAL_TEENS: [&str; 10] = [
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
];
const ORDINAL_TENS: [&str; 8] = [
    "twentieth",
    "thirtieth",
    "fortieth",
    "fiftieth",
    "sixtieth",
    "seventieth",
    "eightieth",
    "ninetieth",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

fn at(list: &[&str], w: &str) -> Option<u64> {
    list.iter().position(|x| *x == w).map(|i| i as u64)
}

fn unit(w: &str) -> Option<u64> {
    at(&UNITS, w).filter(|v| *v > 0)
}

fn digit(w: &str) -> Option<u64> {
    match w {
        "oh" | "o" | "nought" | "naught" => Some(0),
        _ => at(&UNITS, w),
    }
}

fn teen(w: &str) -> Option<u64> {
    at(&TEENS, w).map(|v| v + 10)
}

fn ten(w: &str) -> Option<u64> {
    at(&TENS, w).map(|v| v * 10 + 20)
}

fn scale(w: &str) -> Option<u64> {
    match w {
        "thousand" => Some(1_000),
        "million" => Some(1_000_000),
        "billion" => Some(1_000_000_000),
        "trillion" => Some(1_000_000_000_000),
        _ => None,
    }
}

fn grouped(v: u64) -> String {
    let s = v.to_string();
    if v < 10_000 {
        return s; // yıllar: 1979
    }
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// "2.5 million", "1,250,317", "35,000", "1984".
fn formatted(v: u64) -> String {
    for (size, name) in [
        (1_000_000_000_000, "trillion"),
        (1_000_000_000, "billion"),
        (1_000_000, "million"),
    ] {
        if v >= size && v % (size / 100) == 0 && v / size < 1000 {
            let fraction = format!("{:02}", v % size / (size / 100));
            let fraction = fraction.trim_end_matches('0');
            let dot = if fraction.is_empty() { "" } else { "." };
            return format!("{}{dot}{fraction} {name}", v / size);
        }
    }
    grouped(v)
}

fn with_ordinal_ending(v: u64) -> String {
    let ending = match (v % 100, v % 10) {
        (11..=13, _) => "th",
        (_, 1) => "st",
        (_, 2) => "nd",
        (_, 3) => "rd",
        _ => "th",
    };
    format!("{}{ending}", grouped(v))
}

/// Okunan öbek: kapsadığı sözcük sayısı ve yeni yazımı.
struct Phrase {
    words: usize,
    text: String,
    /// Yalnız düz sayıda: değer; aralıklarda ("two to three hundred") gerekir.
    count: Option<Count>,
    /// 10'dan küçük düz sayı: gerekmedikçe yazıyla kalır.
    small: bool,
}

#[derive(Clone, Copy)]
struct Count {
    value: u64,
    /// Son çarpan ve önündeki sayı: "three hundred" → (3, 100).
    scaled: Option<(u64, u64)>,
}

impl Phrase {
    fn text(words: usize, text: String) -> Self {
        Self {
            words,
            text,
            count: None,
            small: false,
        }
    }
}

struct Reader<'a> {
    text: &'a str,
    /// Sözcüklerin bayt aralıkları ve küçük harfli yazımları.
    spans: Vec<(usize, usize)>,
    words: Vec<String>,
}

impl<'a> Reader<'a> {
    fn new(text: &'a str) -> Self {
        let spans: Vec<_> = re!(r"[^\W\d_]+")
            .find_iter(text)
            .map(|m| (m.start(), m.end()))
            .collect();
        let words = spans.iter().map(|&(a, b)| text[a..b].to_lowercase());
        let words = words.collect();
        Self { text, spans, words }
    }

    fn word(&self, i: usize) -> &str {
        self.words.get(i).map_or("", String::as_str)
    }

    fn before(&self, i: usize) -> &str {
        // Araya noktalama girdiyse önceki sözcük bu öbeğe bağlı değildir.
        match i.checked_sub(1) {
            Some(p) if self.joined(i) => &self.words[p],
            _ => "",
        }
    }

    fn gap(&self, i: usize) -> &str {
        if i == 0 || i >= self.spans.len() {
            return "";
        }
        &self.text[self.spans[i - 1].1..self.spans[i].0]
    }

    /// `i`. sözcük öncekinin devamı mı ("twenty five", "twenty-five")?
    fn joined(&self, i: usize) -> bool {
        matches!(self.gap(i), " " | "-" | "\u{2011}" | "\u{2010}")
    }

    /// Öncekine bağlı `i`. sözcük; değilse boş.
    fn next(&self, i: usize) -> &str {
        if self.joined(i) {
            self.word(i)
        } else {
            ""
        }
    }

    /// 1-99.
    fn small(&self, i: usize) -> Option<(u64, usize)> {
        let w = self.word(i);
        if let Some(t) = ten(w) {
            return Some(match unit(self.next(i + 1)) {
                Some(u) => (t + u, 2),
                None => (t, 1),
            });
        }
        teen(w).or_else(|| unit(w)).map(|v| (v, 1))
    }

    /// `i`de "and"den sonra gelen küçük sayı öncekine eklenebilir mi?
    fn tail(&self, start: usize, i: usize) -> Option<(u64, usize)> {
        if !self.joined(i) {
            return None;
        }
        let (v, n) = self.small(i)?;
        let after = self.next(i + n);
        // "two hundred and three hundred", "five hundred and nineteen ninety"
        if after == "hundred" || (n == 1 && self.year(i).is_some()) {
            return None;
        }
        // "between one hundred and fifty": buradaki "and" aralığı kurar; ancak
        // ardından bir "and" daha gelirse sayının içindedir.
        if self.before(start) == "between" && after != "and" && scale(after).is_none() {
            return None;
        }
        Some((v, n))
    }

    /// 1-9999, yüzlerle: "three hundred and fifty", "twelve hundred".
    fn hundreds(&self, i: usize) -> Option<(u64, usize)> {
        let (mut v, mut n) = match self.word(i) {
            "a" if self.next(i + 1) == "hundred" => (1, 1),
            "hundred" => (1, 0),
            _ => self.small(i)?,
        };
        if (n > 0 && self.next(i + n) != "hundred") || (v > 9 && v % 10 == 0) {
            return Some((v, n));
        }
        v *= 100;
        n += 1;
        let and = usize::from(self.next(i + n) == "and");
        let tail = if and == 1 {
            self.tail(i, i + n + 1)
        } else {
            self.small(i + n)
                .filter(|(_, k)| self.joined(i + n) && self.next(i + n + k) != "hundred")
        };
        if let Some((t, k)) = tail {
            return Some((v + t, n + and + k));
        }
        Some((v, n))
    }

    /// Düz sayı: "two million, three hundred thousand and five".
    fn cardinal(&self, i: usize) -> Option<(Count, usize)> {
        let article = self.word(i) == "a" && scale(self.next(i + 1)).is_some();
        let (mut group, n) = if article { (1, 1) } else { self.hundreds(i)? };
        let mut end = i + n;
        let mut total = 0;
        let mut least = u64::MAX;
        let mut scaled = (group >= 100 && group % 100 == 0).then_some((group / 100, 100));
        while let Some(s) = scale(self.next(end)).filter(|s| *s < least) {
            total += group * s;
            scaled = (total == group * s).then_some((group, s));
            least = s;
            group = 0;
            end += 1;
            let and = usize::from(self.next(end) == "and");
            let comma = self.gap(end) == ", ";
            if !self.joined(end) && !comma {
                break;
            }
            let next = if and == 1 {
                self.tail(i, end + 1)
                    .map(|_| ())
                    .and_then(|_| self.hundreds(end + 1))
            } else {
                self.hundreds(end)
            };
            let Some((g, k)) = next else { break };
            let after = scale(self.next(end + and + k));
            // "one million, two people" iki ayrı sayıdır.
            if (comma && g < 100 && after.is_none()) || after.is_some_and(|x| x >= least) {
                break;
            }
            // "two thousand nineteen ninety"
            if g < 100 && k == 1 && self.year(end + and).is_some() {
                break;
            }
            group = g;
            scaled = None;
            end += and + k;
        }
        let value = total + group;
        Some((Count { value, scaled }, end - i))
    }

    /// "nineteen eighty-four", "twenty oh five", "nineteen eighties".
    fn year(&self, i: usize) -> Option<Phrase> {
        let w = self.word(i);
        let century = teen(w).or_else(|| ten(w).filter(|t| *t == 20))?;
        let second = self.next(i + 1);
        let context = matches!(
            self.before(i),
            "in" | "since" | "of" | "year" | "until" | "till" | "from" | "by" | "before" | "after"
        );
        if century >= 13 {
            if let Some(d) = at(&DECADES, second) {
                return Some(Phrase::text(2, format!("{century}{}0s", d + 2)));
            }
            if second == "hundreds" {
                return Some(Phrase::text(2, format!("{century}00s")));
            }
        }
        let (rest, n) = match second {
            "oh" | "o" => (unit(self.next(i + 2))?, 2),
            _ => self.small(i + 1).filter(|(v, _)| *v >= 10)?,
        };
        if !self.joined(i + 1) {
            return None;
        }
        let after = self.next(i + 1 + n);
        if after == "hundred" || scale(after).is_some() {
            return None;
        }
        // "fifteen sixteen": art arda iki sayı da olabilir; "nineteen twenty" yıldır.
        if (13..19).contains(&century) && rest == century + 1 {
            return None;
        }
        // "ten thirty" saattir, "ten sixty-six" yıl.
        let clear = match century {
            10 => rest >= 60,
            11 | 12 => context && self.day_part(i + 1 + n).is_none(),
            _ => true,
        };
        clear.then(|| Phrase::text(1 + n, format!("{century}{rest:02}")))
    }

    /// `i`den önce biten öbeğin ardından "a.m.", "in the evening" geliyor mu?
    fn day_part(&self, i: usize) -> Option<()> {
        let rest = &self.text[self.spans.get(i.checked_sub(1)?)?.1..];
        re!(r"(?i)^ (?:[ap]\.? ?m\b|in the (?:morning|afternoon|evening)|at night)")
            .is_match(rest)
            .then_some(())
    }

    /// "three thirty p.m.", "at ten fifteen".
    fn time(&self, i: usize) -> Option<Phrase> {
        let hour = teen(self.word(i)).or_else(|| unit(self.word(i)))?;
        let (minute, n) = match self.next(i + 1) {
            "oh" | "o" => (unit(self.next(i + 2))?, 2),
            "" => return None,
            _ => self.small(i + 1).filter(|(v, _)| (10..60).contains(v))?,
        };
        let end = i + 1 + n;
        let told = self.day_part(end).is_some()
            || matches!(self.before(i), "at" | "until" | "till" | "around");
        let counted = matches!(
            self.next(end),
            "hundred"
                | "thousand"
                | "million"
                | "billion"
                | "percent"
                | "per"
                | "dollars"
                | "euros"
                | "pounds"
        );
        (hour <= 12 && told && !counted).then(|| Phrase::text(1 + n, format!("{hour}:{minute:02}")))
    }

    /// "three point one four", "zero point five", "twelve point twenty-five".
    fn decimal(&self, i: usize) -> Option<Phrase> {
        let (whole, n) = match self.word(i) {
            "zero" | "nought" | "naught" | "oh" => (0, 1),
            _ => self.cardinal(i).map(|(c, n)| (c.value, n))?,
        };
        if self.next(i + n) != "point" || (self.before(i) == "at" && whole == 1) {
            return None;
        }
        let mut fraction = String::new();
        let mut end = i + n + 1;
        while let Some(d) = digit(self.next(end)) {
            fraction.push_str(&d.to_string());
            end += 1;
        }
        if fraction.is_empty() {
            let (v, k) = self.small(end).filter(|_| self.joined(end))?;
            fraction = v.to_string();
            end += k;
        }
        Some(Phrase::text(
            end - i,
            format!("{}.{fraction}", grouped(whole)),
        ))
    }

    /// "two and a half million", "a million and a half", "half a million".
    fn with_part(&self, i: usize) -> Option<Phrase> {
        if self.word(i) == "half" {
            let a = usize::from(self.next(i + 1) == "a");
            let size = scale(self.next(i + 1 + a))?;
            return Some(Phrase::text(2 + a, formatted(size / 2)));
        }
        let (count, n) = self.cardinal(i)?;
        let mut end = i + n;
        if self.next(end) != "and" {
            return None;
        }
        let hundredths = match (self.next(end + 1), self.next(end + 2)) {
            ("a", "half") => 50,
            ("a", "quarter") => 25,
            ("three", "quarters") => 75,
            _ => return None,
        };
        end += 3;
        let size = match count.scaled {
            Some((_, s)) if s >= 1_000_000 => s,
            _ => scale(self.next(end)).inspect(|_| end += 1).unwrap_or(1),
        };
        if size == 1 {
            let part = if hundredths == 50 { 5 } else { hundredths };
            return Some(Phrase::text(
                end - i,
                format!("{}.{part}", grouped(count.value)),
            ));
        }
        let whole = if count.value >= size {
            count.value
        } else {
            count.value * size
        };
        Some(Phrase::text(
            end - i,
            formatted(whole + size / 100 * hundredths),
        ))
    }

    /// "twenty-first", "hundred and fiftieth", "May third".
    fn ordinal(&self, i: usize) -> Option<Phrase> {
        let (base, mut n) = self.cardinal(i).map_or((0, 0), |(c, n)| (c.value, n));
        let hundredth = self.next(i + n) == "hundredth" && (1..10).contains(&base);
        if n > 0 && !hundredth && self.next(i + n) == "and" {
            n += 1;
        }
        let w = if n == 0 {
            self.word(i)
        } else {
            self.next(i + n)
        };
        let before = self.before(i);
        let month = |k: usize| {
            let named = |&(a, b): &(usize, usize)| MONTHS.contains(&&self.text[a..b]);
            self.spans.get(k).is_some_and(named)
        };
        let after_month = i > 0 && self.joined(i) && month(i - 1);
        let before_month = self.next(i + n + 1) == "of" && month(i + n + 2);
        let dated = after_month || before_month;
        let value = if hundredth {
            base * 100
        } else if let Some(o) = at(&ORDINAL_UNITS, w).filter(|o| *o > 0) {
            let fits = base % 10 == 0 && (base % 100 != 10 || base == 0);
            // "a twenty-second pause" saniyedir.
            let counted = matches!(
                before,
                "the" | "his" | "her" | "its" | "their" | "our" | "my"
            ) || matches!(self.next(i + n + 1), "century" | "anniversary");
            if !fits || (w == "second" && !dated && !counted) || (base == 0 && !dated) {
                return None;
            }
            base + o
        } else {
            let o = at(&ORDINAL_TEENS, w)
                .map(|v| v + 10)
                .or_else(|| at(&ORDINAL_TENS, w).map(|v| v * 10 + 20))?;
            // "one twentieth", "a tenth of" kesirdir.
            let fraction =
                base == 0 && (matches!(before, "a" | "an" | "one") || self.small_before(i));
            if base % 100 != 0 || fraction {
                return None;
            }
            base + o
        };
        Some(Phrase::text(n + 1, with_ordinal_ending(value)))
    }

    fn small_before(&self, i: usize) -> bool {
        unit(self.before(i)).is_some()
    }

    /// "nine one one", "five oh two": üç ya da daha çok tek rakam.
    fn digits_in_a_row(&self, i: usize) -> Option<Phrase> {
        let mut out = digit(self.word(i))
            .filter(|_| self.word(i) != "o")?
            .to_string();
        while let Some(d) = digit(self.next(i + out.len())) {
            out.push_str(&d.to_string());
        }
        let n = out.len();
        let more = self.next(i + n);
        let ends = ten(more).is_none()
            && teen(more).is_none()
            && !matches!(more, "hundred" | "point")
            && scale(more).is_none();
        (n >= 3 && ends).then(|| Phrase::text(n, out))
    }

    fn plain(&self, i: usize) -> Option<Phrase> {
        // "a few hundred", "several thousand", "hundreds": sayı söylenmemiştir.
        let vague = matches!(
            self.before(i),
            "few" | "several" | "many" | "couple" | "of" | "the"
        );
        let (count, n) = self.cardinal(i)?;
        let bare = matches!(self.word(i), "a" | "hundred") && n <= 2 && count.scaled.is_some();
        if n == 0 || bare || (vague && self.word(i) == "hundred") {
            return None;
        }
        let end = i + n;
        // "three fifty", "five twenty": fiyat, saat ya da sayı olabilir.
        let glued =
            count.value < 13 && self.joined(end) && self.small(end).is_some_and(|x| x.0 > 9);
        let part = at(&ORDINAL_UNITS, self.next(end).trim_end_matches('s')).is_some()
            && self.next(end) != "seconds"
            && self.next(end).ends_with('s');
        if glued || part {
            return Some(Phrase::text(0, String::new()));
        }
        let first = self.spans[i].0;
        let sentence_start = re!(r#"(?:^|[.!?:]["”']?\s+)["“']?$"#).is_match(&self.text[..first]);
        let title = n == 1
            && !sentence_start
            && self.text[first..].starts_with(char::is_uppercase)
            && self.gap(i) == " ";
        if title {
            return None; // "Ocean's Eleven", "the Big Ten"
        }
        let small = count.value < 10
            && !(self.next(end) == "percent"
                || (self.next(end) == "per" && self.next(end + 1) == "cent"));
        Some(Phrase {
            words: n,
            text: formatted(count.value),
            count: Some(count),
            small,
        })
    }

    /// "five dollars and fifty cents", "ten pounds twenty".
    fn price(&self, i: usize) -> Option<Phrase> {
        let (count, n) = self.cardinal(i)?;
        let mut end = i + n;
        let coin = self.next(end);
        if !matches!(
            coin,
            "dollar" | "dollars" | "euro" | "euros" | "pound" | "pounds" | "lira" | "liras"
        ) {
            return None;
        }
        end += 1;
        let and = usize::from(self.next(end) == "and");
        if !self.joined(end + and) {
            return None;
        }
        let (cents, k) = self.small(end + and)?;
        end += and + k;
        let named = matches!(self.next(end), "cent" | "cents" | "pence" | "kurush");
        let closes = !self.joined(end) || matches!(self.next(end), "a" | "per" | "each" | "for");
        if named {
            end += 1;
        } else if and == 1 || cents < 10 || !closes {
            return None;
        }
        Some(Phrase::text(
            end - i,
            format!("{}.{cents:02} {coin}", grouped(count.value)),
        ))
    }

    fn phrase(&self, i: usize) -> Option<Phrase> {
        // Sıra önemlidir: önce en çok bağlam isteyen okuyuş.
        self.price(i)
            .or_else(|| self.time(i))
            .or_else(|| self.year(i))
            .or_else(|| self.digits_in_a_row(i))
            .or_else(|| self.decimal(i))
            .or_else(|| self.with_part(i))
            .or_else(|| self.ordinal(i))
            .or_else(|| self.plain(i))
    }

    /// "five to ten", "two or three hundred": iki uç aynı biçimde yazılır,
    /// ortak çarpan ikisine de verilir.
    fn range(&self, i: usize, low: &mut Phrase) {
        let end = i + low.words;
        let link = self.next(end);
        let links = matches!(link, "to" | "or") || (link == "and" && self.before(i) == "between");
        let Some(count) = low.count.filter(|_| links && self.joined(end + 1)) else {
            return;
        };
        let Some(high) = self.phrase(end + 1).filter(|p| p.words > 0) else {
            return;
        };
        if let Some((times, size)) = high.count.and_then(|c| c.scaled) {
            if count.scaled.is_none() && count.value < times && size < 1_000_000 {
                low.text = formatted(count.value * size);
                low.small = false;
            }
        }
        low.small &= high.small;
    }
}

/// `text` içindeki söylenmiş sayıları rakama çevirir.
pub fn digits(text: &str) -> String {
    let r = Reader::new(text);
    let mut out = String::with_capacity(text.len());
    let (mut last, mut i) = (0, 0);
    // Aralığın ilk ucu rakama çevrildiyse ikincisi de çevrilir.
    let mut keep_small = true;
    while i < r.words.len() {
        // "3 hundred", "5 ten": rakama bitişik sözcüğe dokunulmaz.
        let after_digit = re!(r"\d[ -]?$").is_match(&text[..r.spans[i].0]);
        let Some(mut p) = r.phrase(i).filter(|_| !after_digit) else {
            i += 1;
            continue;
        };
        if p.words == 0 {
            // İki türlü okunabilen öbek bütünüyle bırakılır.
            i += 1;
            while r.joined(i) && r.small(i).is_some() {
                i += r.small(i).map_or(1, |x| x.1);
            }
            continue;
        }
        r.range(i, &mut p);
        let small = p.small && keep_small;
        keep_small = true;
        if !small {
            out.push_str(&text[last..r.spans[i].0]);
            out.push_str(&p.text);
            last = r.spans[i + p.words - 1].1;
        }
        i += p.words;
    }
    out.push_str(&text[last..]);
    super::mixed::join(&out, "en", grouped)
}

#[cfg(test)]
mod tests {
    use super::digits;

    fn all(cases: &[(&str, &str)]) {
        let wrong: Vec<_> = cases
            .iter()
            .map(|(said, want)| (*said, *want, digits(said)))
            .filter(|(_, want, got)| want != got)
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    fn unchanged(cases: &[&str]) {
        all(&cases.iter().map(|c| (*c, *c)).collect::<Vec<_>>());
    }

    #[test]
    fn cardinals() {
        all(&[
            ("twenty-five chairs", "25 chairs"),
            ("Twenty five chairs", "25 chairs"),
            ("one hundred and five boxes", "105 boxes"),
            ("one hundred five boxes", "105 boxes"),
            ("a hundred and twenty boxes", "120 boxes"),
            ("hundred and twenty boxes", "120 boxes"),
            ("three hundred boxes", "300 boxes"),
            ("twelve hundred boxes", "1200 boxes"),
            ("twenty-five hundred boxes", "2500 boxes"),
            ("four thousand and six", "4006"),
            ("thirty-five thousand", "35,000"),
            ("one hundred and thirty-two thousand", "132,000"),
            ("one hundred and two thousand", "102,000"),
            (
                "six hundred twelve thousand four hundred and nine",
                "612,409",
            ),
            ("two million, three hundred thousand", "2.3 million"),
            (
                "two million three hundred and six thousand and forty",
                "2,306,040",
            ),
            ("seven billion", "7 billion"),
            ("ten, twenty, thirty", "10, 20, 30"),
            ("one million, two people", "1 million, two people"),
        ]);
    }

    #[test]
    fn years_and_decades() {
        all(&[
            ("in nineteen eighty-four", "in 1984"),
            ("in nineteen oh five", "in 1905"),
            ("in nineteen hundred", "in 1900"),
            ("in nineteen hundred and five", "in 1905"),
            ("in eighteen forty eight.", "in 1848."),
            ("twenty twenty-one was hard", "2021 was hard"),
            ("the twenty ten budget", "the 2010 budget"),
            ("two thousand and eight", "2008"),
            ("two thousand twelve", "2012"),
            ("in ten sixty-six", "in 1066"),
            ("the nineteen-eighties", "the 1980s"),
            ("the eighteen hundreds", "the 1800s"),
            (
                "from nineteen fourteen to nineteen eighteen",
                "from 1914 to 1918",
            ),
            (
                "between nineteen ten and nineteen twenty",
                "between 1910 and 1920",
            ),
            ("May fifth, nineteen forty-nine", "May 5th, 1949"),
        ]);
    }

    #[test]
    fn decimals_halves_and_percentages() {
        all(&[
            ("three point one four", "3.14"),
            ("zero point five percent", "0.5 percent"),
            ("two point oh five", "2.05"),
            ("twelve point twenty-five", "12.25"),
            ("one point five million", "1.5 million"),
            ("two and a half million", "2.5 million"),
            ("a million and a half", "1.5 million"),
            ("two and a half hours", "2.5 hours"),
            ("six and three quarters", "6.75"),
            ("half a million", "500,000"),
            ("half a billion", "500 million"),
            ("five percent", "5 percent"),
            ("five per cent", "5 per cent"),
            ("sixty-two percent", "62 percent"),
        ]);
    }

    #[test]
    fn prices_times_and_digit_strings() {
        all(&[
            ("five dollars and fifty cents", "5.50 dollars"),
            ("three euros and five cents", "3.05 euros"),
            ("ten pounds twenty.", "10.20 pounds."),
            ("a hundred and ten dollars", "110 dollars"),
            ("at ten thirty", "at 10:30"),
            ("three fifteen p.m.", "3:15 p.m."),
            ("nine oh five in the morning", "9:05 in the morning"),
            ("room five oh two", "room 502"),
            ("call nine one one", "call 911"),
        ]);
    }

    #[test]
    fn ordinals_and_dates() {
        all(&[
            ("the twenty-first century", "the 21st century"),
            ("the nineteenth century", "the 19th century"),
            ("the twenty second of June", "the 22nd of June"),
            (
                "the hundred and fiftieth anniversary",
                "the 150th anniversary",
            ),
            ("his hundred and first speech", "his 101st speech"),
            ("on May third", "on May 3rd"),
            ("the third of May", "the 3rd of May"),
            ("a twenty-second pause", "a 20-second pause"),
        ]);
    }

    #[test]
    fn ranges() {
        all(&[
            ("ten to fifteen people", "10 to 15 people"),
            ("five to ten people", "5 to 10 people"),
            ("two to three hundred people", "200 to 300 people"),
            ("ten to fifteen thousand people", "10,000 to 15,000 people"),
            ("two or three thousand people", "2000 or 3000 people"),
            ("five to ten million", "5 to 10 million"),
            ("one to one and a half million", "1 to 1.5 million"),
            ("from five hundred to two thousand", "from 500 to 2000"),
            ("between five and ten", "between 5 and 10"),
            ("between one hundred and two hundred", "between 100 and 200"),
            (
                "between one hundred and fifty and two hundred",
                "between 150 and 200",
            ),
            (
                "between two hundred and fifteen hundred",
                "between 200 and 1500",
            ),
        ]);
    }

    #[test]
    fn what_is_not_a_clear_number_stays() {
        unchanged(&[
            "one of them and no one else",
            "two or three people",
            "at one point we stopped",
            "at one point two people left",
            "hundreds of thousands of people",
            "a few hundred people",
            "a hundred times",
            "a thousand reasons",
            "two thirds of the vote",
            "one twentieth of the land",
            "a tenth of the land",
            "wait a second",
            "it cost three fifty",
            "Ocean's Eleven",
            "the first and second",
            "in 1984 there were 3,500 of them",
            "She may third it",
        ]);
    }
}
