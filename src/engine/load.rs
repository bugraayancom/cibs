//! Komut satırından verilen yollara bakıp uygun motorları kurar.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::Args;

use super::checked::CheckedTranslator;
use super::TextTranslator;
use crate::error::{Error, Result};
use crate::glossary::Glossary;
use crate::live::ear::SecondEar;
#[cfg(feature = "cpu")]
use crate::live::knownnames::KnownNames;
use crate::live::lanes::{AsrLane, AsrRouter, MtLane};
use crate::live::secondpass::WordList;
use crate::live::session::Engines;
use crate::live::vad::{EnergyVad, Vad};

/// Bütün komutların ortak model seçenekleri.
///
/// `--models` verilirse şu düzen aranır: `tanima/*.gguf`, `vad/*.gguf`,
/// `ceviri/<kaynak>-<hedef>/` (Firefox), `ceviri-kesin/<ad>/` (OPUS-MT),
/// `ikinci/` (biten Türkçe cümle için: `sozcukler.txt`, `bilinen_adlar.txt` ve
/// cümleyi yeniden dinleyen iki model, `oayk/` ile `kroko/`), `sozluk.tsv`, `adlar.txt` (her satırda bir ad). Tek tek verilen
/// yollar bunların önüne geçer; model değiştirmek dosya değiştirmektir.
///
/// Tanıma klasöründeki dosya adı dilleri söyler: `tr_kulak.gguf` yalnız
/// Türkçe, `en-de-fr_parakeet.gguf` bu üç dil, `genel_whisper.gguf` kalan her
/// dil içindir.
#[derive(Debug, Clone, Default, Args)]
pub struct EngineArgs {
    /// Model klasörü (tanima/, ceviri/, vad/, sozluk.tsv).
    #[arg(long, env = "CIBS_MODELS")]
    pub models: Option<PathBuf>,

    /// Konuşma tanıma: GGUF dosyası, dillere göre adlandırılmış GGUF klasörü
    /// ya da (Mac) Qwen3-ASR klasörü.
    #[arg(long, visible_alias = "model-dir")]
    pub asr: Option<PathBuf>,

    /// Çeviri modeli: Firefox modelleri klasörü ya da (Mac) Qwen3 klasörü.
    #[arg(long, visible_alias = "translator-dir")]
    pub mt: Option<PathBuf>,

    /// Kesin cümleler için daha iyi, yavaş model: OPUS-MT klasörü. Yoksa
    /// `--mt` modeli kesin cümleleri de çevirir.
    #[arg(long)]
    pub final_mt: Option<PathBuf>,

    /// Taslaklar için ayrı, hızlı çeviri modeli (isteğe bağlı).
    #[arg(long)]
    pub draft_mt: Option<PathBuf>,

    /// Sessizlik algılama modeli (Silero GGUF). Yoksa ses düzeyine bakılır.
    #[arg(long)]
    pub vad: Option<PathBuf>,

    /// Terim ve ad sözlüğü (sekmeyle ayrılmış; ilk satır dil kodları).
    #[arg(long)]
    pub glossary: Option<PathBuf>,

    /// Biten Türkçe cümleleri yeniden dinleme (iki küçük modelle oylama).
    #[arg(long)]
    pub no_second_pass: bool,

    /// Kullanılacak toplam işlemci çekirdeği; 0 = kendisi seçsin.
    #[arg(long, default_value_t = 0)]
    pub threads: usize,

    /// Akışlı tanımada ileriye bakılan kare (80 ms): küçük = erken, büyük = doğru.
    #[arg(long)]
    pub lookahead: Option<i32>,
}

impl EngineArgs {
    fn in_models(&self, sub: &str) -> Option<PathBuf> {
        let p = self.models.as_ref()?.join(sub);
        p.exists().then_some(p)
    }

    #[cfg(feature = "cpu")]
    fn gguf_in(&self, sub: &str) -> Option<PathBuf> {
        ggufs(&self.in_models(sub)?).into_iter().next()
    }

    fn total_threads(&self) -> usize {
        match self.threads {
            0 => std::thread::available_parallelism().map_or(4, |n| n.get().clamp(2, 8)),
            n => n,
        }
    }

    /// `(tanıma, çeviri)` iş parçacığı sayıları.
    fn split_threads(&self) -> (usize, usize) {
        let total = self.total_threads();
        // Asıl yük tanımadır; çeviri kısa sürer, çekirdekleri onunla paylaşır.
        // Dörtten çok iş parçacığı tanımayı artık hızlandırmıyor.
        let recognition = if total <= 2 {
            total
        } else {
            (total - 1).min(4)
        };
        (recognition, total.div_ceil(2))
    }

    pub fn load(&self) -> Result<Engines> {
        self.load_with(true)
    }

    /// Yalnız çeviri modelini yükler; tanıma istenirse hata döner.
    pub fn load_translation(&self) -> Result<Engines> {
        self.load_with(false)
    }

    fn load_with(&self, recognition: bool) -> Result<Engines> {
        let (asr_threads, mt_threads) = self.split_threads();
        #[cfg(feature = "mlx")]
        let gpu = super::mlx::GpuLock::default();

        if !recognition {
            let mt = self.translation(
                mt_threads,
                #[cfg(feature = "mlx")]
                &gpu,
            )?;
            return Ok(Engines {
                asr: AsrRouter::default(),
                mt,
                draft_mt: None,
                second: None,
                vad: Arc::new(|| Box::new(EnergyVad::default())),
                glossary: Arc::new(self.load_glossary()?),
            });
        }

        let asr = self
            .asr
            .clone()
            .or_else(|| self.in_models("tanima"))
            .ok_or_else(|| {
                Error::Config("tanıma modeli verilmedi (--asr ya da --models)".into())
            })?;
        let asr = self.load_asr(
            &asr,
            asr_threads,
            #[cfg(feature = "mlx")]
            &gpu,
        )?;

        let mt = self.translation(
            mt_threads,
            #[cfg(feature = "mlx")]
            &gpu,
        )?;
        // Kesin model yavaşsa taslaklar kendi şeridinde, onu beklemeden döner.
        let split = self.strong_dir().is_some();
        let drafts = match &self.draft_mt {
            None if split => self.translation_dir(),
            p => p.clone(),
        };
        let draft_mt = match &drafts {
            Some(p) => Some(spawn_mt(
                p.clone(),
                None,
                mt_threads,
                #[cfg(feature = "mlx")]
                gpu.clone(),
            )?),
            None => None,
        };
        Ok(Engines {
            asr,
            mt,
            draft_mt,
            second: self.second_ear(),
            vad: self.vad_factory()?,
            glossary: Arc::new(self.load_glossary()?),
        })
    }

    /// Türkçe sözcük listeleri ve biten cümleyi yeniden dinleyen iki model.
    /// Modellerden biri ya da kitaplığı yoksa yalnız listeler kullanılır.
    #[cfg(feature = "cpu")]
    fn second_ear(&self) -> Option<SecondEar> {
        use super::sherpa::{complete, library_dir, TwoZipformers};
        let dir = self.in_models("ikinci")?;
        let Ok(words) = std::fs::read_to_string(dir.join("sozcukler.txt")) else {
            tracing::warn!(dir = %dir.display(), "ikinci dinleyiş kapalı: sozcukler.txt eksik");
            return None;
        };
        let words = WordList::parse(&words);
        let known = std::fs::read_to_string(dir.join("bilinen_adlar.txt")).unwrap_or_default();
        let library = library_dir(&dir);
        let ear = match (complete(&dir), library) {
            _ if self.no_second_pass => SecondEar::lists_only(words),
            (Ok(()), Some(library)) => {
                // Yarısı: canlı tanıma ve çeviriye yer kalsın.
                let threads = (self.total_threads() / 2).clamp(1, 4) as i32;
                SecondEar::spawn(
                    words,
                    move || Ok(Box::new(TwoZipformers::load(&library, &dir, threads)?)),
                    crate::live::ear::free_memory,
                )
            }
            (files, library) => {
                let why = match files {
                    Err(e) => e.to_string(),
                    Ok(()) => "sherpa-onnx kitaplığı bulunamadı".to_string(),
                };
                if library.is_some() || dir.join("oayk").exists() || dir.join("kroko").exists() {
                    tracing::warn!(%why, "ikinci dinleyiş kapalı");
                }
                SecondEar::lists_only(words)
            }
        };
        Some(ear.with_known(KnownNames::parse(&known)))
    }

    #[cfg(not(feature = "cpu"))]
    fn second_ear(&self) -> Option<SecondEar> {
        None
    }

    fn translation_dir(&self) -> Option<PathBuf> {
        self.mt.clone().or_else(|| self.in_models("ceviri"))
    }

    /// Kesin cümle modelinin klasörü, bu derleme onu çalıştırabiliyorsa.
    fn strong_dir(&self) -> Option<PathBuf> {
        let dir = self
            .final_mt
            .clone()
            .or_else(|| self.in_models("ceviri-kesin"))?;
        if cfg!(feature = "opus") {
            return Some(dir);
        }
        tracing::warn!("bu derleme OPUS-MT içermiyor (--features opus); kesin cümleleri de --mt modeli çevirecek");
        None
    }

    fn translation(
        &self,
        threads: usize,
        #[cfg(feature = "mlx")] gpu: &super::mlx::GpuLock,
    ) -> Result<Option<MtLane>> {
        let Some(path) = self.translation_dir() else {
            return Ok(None);
        };
        Ok(Some(spawn_mt(
            path,
            self.strong_dir(),
            threads,
            #[cfg(feature = "mlx")]
            gpu.clone(),
        )?))
    }

    fn load_glossary(&self) -> Result<Glossary> {
        let glossary = match self
            .glossary
            .clone()
            .or_else(|| self.in_models("sozluk.tsv"))
        {
            Some(p) => Glossary::load(&p)?,
            None => Glossary::default(),
        };
        // Kurumun sürekli geçen adları; toplantıya özel olanlar ekrandan eklenir.
        match self.in_models("adlar.txt") {
            Some(p) => {
                let names = std::fs::read_to_string(&p).map_err(|e| Error::io(&p, e))?;
                Ok(glossary.with_names(&names))
            }
            None => Ok(glossary),
        }
    }

    fn load_asr(
        &self,
        path: &Path,
        threads: usize,
        #[cfg(feature = "mlx")] gpu: &super::mlx::GpuLock,
    ) -> Result<AsrRouter> {
        #[cfg(feature = "mlx")]
        if path.join("config.json").is_file() {
            let model = super::mlx::MlxRecognizer::load(path, gpu.clone())?;
            return Ok(AsrRouter::single(AsrLane::spawn(Box::new(model))));
        }
        #[cfg(feature = "cpu")]
        {
            let load = |p: &Path| -> Result<AsrLane> {
                let model = super::ggml_asr::GgmlRecognizer::load(p, threads, self.lookahead)?;
                Ok(AsrLane::spawn(Box::new(model)))
            };
            if path.is_file() {
                return Ok(AsrRouter::single(load(path)?));
            }
            let mut router = AsrRouter::default();
            let lookahead = self.lookahead;
            for file in ggufs(path) {
                let languages = file_languages(&file);
                if languages.is_empty() {
                    router.add(load(&file)?);
                    continue;
                }
                let name = file
                    .file_stem()
                    .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
                router.add_lazy(languages, name, move || {
                    let model = super::ggml_asr::GgmlRecognizer::load(&file, threads, lookahead)?;
                    Ok(AsrLane::spawn(Box::new(model)))
                });
            }
            if router.is_empty() {
                return Err(no_model(path));
            }
            Ok(router)
        }
        #[cfg(not(feature = "cpu"))]
        {
            let _ = threads;
            Err(no_model(path))
        }
    }

    fn vad_factory(&self) -> Result<Arc<dyn Fn() -> Box<dyn Vad> + Send + Sync>> {
        #[cfg(feature = "cpu")]
        if let Some(path) = self.vad.clone().or_else(|| self.gguf_in("vad")) {
            // Bozuk ya da yanlış dosya oturum açılınca değil, şimdi anlaşılsın.
            super::ggml_asr::SileroVad::load(&path)?;
            return Ok(Arc::new(move || {
                match super::ggml_asr::SileroVad::load(&path) {
                    Ok(v) => Box::new(v) as Box<dyn Vad>,
                    Err(e) => {
                        tracing::error!(error = %e, "sessizlik modeli açılamadı, yedek kullanılıyor");
                        Box::new(EnergyVad::default())
                    }
                }
            }));
        }
        tracing::warn!("sessizlik modeli yok; ses düzeyine bakan yedek kullanılıyor");
        Ok(Arc::new(|| Box::new(EnergyVad::default())))
    }
}

fn spawn_mt(
    path: PathBuf,
    strong: Option<PathBuf>,
    threads: usize,
    #[cfg(feature = "mlx")] gpu: super::mlx::GpuLock,
) -> Result<MtLane> {
    MtLane::spawn(move || {
        let base = load_mt(
            &path,
            threads,
            #[cfg(feature = "mlx")]
            &gpu,
        )?;
        let strong = strong.and_then(|p| load_strong(&p, threads));
        Ok(Box::new(CheckedTranslator::new(base, strong)))
    })
}

/// Kesin cümle modeli açılamazsa kurulum yine çalışır, yalnız uyarır.
#[cfg(feature = "opus")]
fn load_strong(path: &Path, threads: usize) -> Option<Box<dyn TextTranslator>> {
    match super::opus::OpusTranslator::open(path, threads) {
        Ok(m) => Some(Box::new(m)),
        Err(e) => {
            tracing::warn!(error = %e, "kesin cümle modeli açılamadı");
            None
        }
    }
}

#[cfg(not(feature = "opus"))]
fn load_strong(_path: &Path, _threads: usize) -> Option<Box<dyn TextTranslator>> {
    None
}

fn load_mt(
    path: &Path,
    threads: usize,
    #[cfg(feature = "mlx")] gpu: &super::mlx::GpuLock,
) -> Result<Box<dyn TextTranslator>> {
    let _ = threads;
    #[cfg(feature = "mlx")]
    if path.join("config.json").is_file() {
        return Ok(Box::new(super::mlx::MlxTranslator::load(
            path,
            gpu.clone(),
        )?));
    }
    #[cfg(feature = "cpu")]
    if path.is_dir() {
        return Ok(Box::new(super::fx::FxTranslator::open(path)?));
    }
    Err(Error::Config(format!(
        "çeviri modeli açılamadı (bu derleme bu türü desteklemiyor olabilir): {}",
        path.display()
    )))
}

#[cfg(any(feature = "cpu", feature = "mlx"))]
fn no_model(path: &Path) -> Error {
    Error::Config(format!("tanıma modeli açılamadı: {}", path.display()))
}

#[cfg(feature = "cpu")]
fn ggufs(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    files.sort();
    files
}

/// `en-de-fr_parakeet.gguf` → ["en", "de", "fr"]; önek dil listesi değilse boş.
pub fn file_languages(path: &Path) -> Vec<String> {
    let name = path.file_stem().map(|s| s.to_string_lossy().to_lowercase());
    let Some((prefix, _)) = name.as_deref().and_then(|n| n.split_once('_')) else {
        return Vec::new();
    };
    prefix
        .split('-')
        .map(|l| {
            crate::config::LANGUAGE_CODE_TO_NAME
                .iter()
                .find(|(code, _)| *code == l)
                .map(|(code, _)| (*code).to_string())
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_name_declares_languages() {
        let f = |n: &str| file_languages(Path::new(n));
        assert_eq!(f("tr_kulak-f32.gguf"), ["tr"]);
        assert_eq!(f("en-de-ru_parakeet.gguf"), ["en", "de", "ru"]);
        assert!(f("genel_whisper.gguf").is_empty());
        assert!(f("whisper-turbo-q8_0.gguf").is_empty());
    }
}
