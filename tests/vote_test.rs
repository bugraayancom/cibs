//! Üçlü oylama, ölçümlerde kullanılan Python örneğiyle aynı sonucu veriyor mu?
//! Örnekler depoda değildir; klasörünü `CIBS_OYLAMA_ORNEK` verir.

use qwen3_asr::live::text::Word;
use qwen3_asr::live::vote::vote;

#[test]
fn matches_the_reference_on_recorded_sentences() {
    let Ok(dir) = std::env::var("CIBS_OYLAMA_ORNEK") else {
        return;
    };
    let words = |v: &serde_json::Value| -> Vec<Word> {
        let words = v.as_str().unwrap().split_whitespace();
        words.map(|w| Word::new(w, 0.0, 0.0)).collect()
    };
    let vectors = std::fs::read_to_string(format!("{dir}/vectors.jsonl")).unwrap();
    let mut wrong = Vec::new();
    for line in vectors.lines() {
        let r: serde_json::Value = serde_json::from_str(line).unwrap();
        let got = vote(&words(&r["live"]), &words(&r["a"]), &words(&r["b"]));
        let got: Vec<&str> = got.iter().map(|w| w.text.as_str()).collect();
        if got.join(" ") != r["out"].as_str().unwrap() {
            wrong.push(format!("{}\n  beklenen {}", got.join(" "), r["out"]));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} fark\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
