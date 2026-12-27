//! Yanıt biçimleri: düz metin, JSON ve altyazı (SRT, WebVTT).

use crate::offline::{Line, Recording};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Json,
    VerboseJson,
    Text,
    Srt,
    Vtt,
}

impl std::str::FromStr for Format {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        Ok(match s.trim() {
            "" | "json" => Self::Json,
            "verbose_json" => Self::VerboseJson,
            "text" => Self::Text,
            "srt" => Self::Srt,
            "vtt" => Self::Vtt,
            other => {
                return Err(format!(
                    "bilinmeyen response_format: {other:?} (json, verbose_json, text, srt, vtt)"
                ))
            }
        })
    }
}

/// Ekranda bir seferde okunabilecek en uzun altyazı (karakter).
const MAX_CUE_CHARS: usize = 84;

/// Bir cümleyi okunabilir altyazılara böler; süre harf sayısıyla paylaşılır.
fn cues(line: &Line, target: Option<&str>) -> Vec<(f64, f64, String)> {
    let text = match target {
        Some(t) => line.tr.get(t).map_or("", String::as_str),
        None => &line.text,
    };
    let words: Vec<&str> = text.split_whitespace().collect();
    let total: usize = words.iter().map(|w| w.chars().count() + 1).sum();
    if total == 0 {
        return Vec::new();
    }
    let n = total.div_ceil(MAX_CUE_CHARS);
    let share = total.div_ceil(n);
    let mut out: Vec<(f64, f64, String)> = Vec::new();
    let (mut used, mut cue, mut cue_len, mut cue_start) = (0, String::new(), 0, line.start);
    let span = (line.end - line.start).max(0.5);
    for (i, w) in words.iter().enumerate() {
        if !cue.is_empty() {
            cue.push(' ');
        }
        cue.push_str(w);
        let len = w.chars().count() + 1;
        used += len;
        cue_len += len;
        if i + 1 == words.len() || cue_len >= share {
            let end = line.start + span * used as f64 / total as f64;
            out.push((cue_start, end, std::mem::take(&mut cue)));
            cue_start = end;
            cue_len = 0;
        }
    }
    out
}

fn stamp(t: f64, sep: char) -> String {
    let ms = (t.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}{sep}{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// SubRip altyazısı. `target` verilirse çeviri, verilmezse özgün metin.
pub fn srt(rec: &Recording, target: Option<&str>) -> String {
    rec.lines
        .iter()
        .flat_map(|l| cues(l, target))
        .enumerate()
        .map(|(i, (a, b, text))| {
            format!(
                "{}\n{} --> {}\n{text}\n\n",
                i + 1,
                stamp(a, ','),
                stamp(b, ',')
            )
        })
        .collect()
}

/// WebVTT altyazısı.
pub fn vtt(rec: &Recording, target: Option<&str>) -> String {
    let body: String = rec
        .lines
        .iter()
        .flat_map(|l| cues(l, target))
        .map(|(a, b, text)| {
            // "-->" ve "<" WebVTT'de özel anlam taşır.
            let text = text
                .replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;");
            format!("{} --> {}\n{text}\n\n", stamp(a, '.'), stamp(b, '.'))
        })
        .collect();
    format!("WEBVTT\n\n{body}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec() -> Recording {
        let long = "sözcük ".repeat(30);
        Recording {
            lines: vec![
                Line {
                    start: 1.0,
                    end: 2.5,
                    text: "Merhaba.".into(),
                    tr: [("en".to_string(), "Hello <all>.".to_string())].into(),
                },
                Line {
                    start: 3661.0,
                    end: 3671.0,
                    text: long.trim().into(),
                    tr: Default::default(),
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn srt_has_numbered_cues_and_comma_times() {
        let s = srt(&rec(), None);
        assert!(s.starts_with("1\n00:00:01,000 --> 00:00:02,500\nMerhaba.\n\n2\n01:01:01,000 --> "));
        assert!(s.lines().all(|l| l.chars().count() <= MAX_CUE_CHARS + 10));
        assert!(s.trim_end().contains("--> 01:01:11,000"));
    }

    #[test]
    fn vtt_uses_translation_and_escapes() {
        let s = vtt(&rec(), Some("en"));
        assert_eq!(
            s,
            "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nHello &lt;all&gt;.\n\n"
        );
    }

    #[test]
    fn unknown_format_is_an_error() {
        assert_eq!("srt".parse(), Ok(Format::Srt));
        assert_eq!("".parse(), Ok(Format::Json));
        assert!("pdf".parse::<Format>().is_err());
    }
}
