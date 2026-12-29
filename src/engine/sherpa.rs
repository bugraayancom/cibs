//! Biten Türkçe cümleyi yeniden dinleyen iki küçük model: sherpa-onnx 2.0.4
//! (Apache-2.0) ile çalışan iki Zipformer. Kitaplık çalışırken, yalnız bu iş
//! için yüklenir; derlemeye bağlanmaz ve hiçbir zaman ağdan indirilmez.
//! Bulunamazsa oylama kapalı kalır, gerisi etkilenmez.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

use libloading::Library;

use crate::audio::SAMPLE_RATE;
use crate::error::{Error, Result};
use crate::live::ear::{Heard, Listeners};
use crate::live::text::Word;

/// Aşağıdaki yapıların düzeni bu sürümündür.
const VERSION: &str = "2.0.4";

/// Çevrimdışı modelin penceresi 30 saniyede biter (sn).
const LONGEST: usize = 28;
/// Daha uzun cümle, bu aralığın en sessiz yerinden bölünür (sn).
const CUT: std::ops::Range<usize> = 18..27;

#[cfg(windows)]
const FILES: [&str; 2] = ["onnxruntime.dll", "sherpa-onnx-c-api.dll"];
#[cfg(target_os = "macos")]
const FILES: [&str; 2] = ["libonnxruntime.dylib", "libsherpa-onnx-c-api.dylib"];
#[cfg(not(any(windows, target_os = "macos")))]
const FILES: [&str; 2] = ["libonnxruntime.so", "libsherpa-onnx-c-api.so"];

/// `c-api.h` içindeki ayar yapıları. Kullanılmayan alanlar sıfırdır (varsayılan
/// demektir) ve toplu ayrılmıştır; düzen 64 bitlik bütün sistemlerde aynıdır.
#[repr(C)]
struct Transducer {
    encoder: *const c_char,
    decoder: *const c_char,
    joiner: *const c_char,
}

#[repr(C)]
struct OfflineConfig {
    sample_rate: i32,
    feature_dim: i32,
    model: Transducer,
    _other_models: [usize; 9],
    tokens: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
    _more_models: [usize; 52],
    decoding_method: *const c_char,
    _rest: [usize; 11],
}

#[repr(C)]
struct OnlineConfig {
    sample_rate: i32,
    feature_dim: i32,
    model: Transducer,
    _other_models: [usize; 3],
    tokens: *const c_char,
    num_threads: i32,
    provider: *const c_char,
    debug: i32,
    _more_models: [usize; 8],
    decoding_method: *const c_char,
    _rest: [usize; 15],
}

const _: () = {
    assert!(std::mem::size_of::<usize>() == 8);
    assert!(std::mem::size_of::<OfflineConfig>() == 640);
    assert!(std::mem::offset_of!(OfflineConfig, tokens) == 8 + 96);
    assert!(std::mem::offset_of!(OfflineConfig, provider) == 8 + 112);
    assert!(std::mem::offset_of!(OfflineConfig, decoding_method) == 544);
    assert!(std::mem::size_of::<OnlineConfig>() == 280);
    assert!(std::mem::offset_of!(OnlineConfig, tokens) == 8 + 48);
    assert!(std::mem::offset_of!(OnlineConfig, provider) == 8 + 64);
    assert!(std::mem::offset_of!(OnlineConfig, decoding_method) == 152);
};

type Handle = *const c_void;
type Accept = unsafe extern "C" fn(Handle, i32, *const f32, i32);

/// Kitaplığın kullanılan işlevleri. `Library`ler işlevlerden uzun yaşamalıdır:
/// süreç boyunca açık tutulurlar.
struct Api {
    new_offline: unsafe extern "C" fn(*const OfflineConfig) -> Handle,
    offline_stream: unsafe extern "C" fn(Handle) -> Handle,
    offline_accept: Accept,
    offline_decode: unsafe extern "C" fn(Handle, Handle),
    offline_result: unsafe extern "C" fn(Handle) -> *const c_char,
    free_offline_result: unsafe extern "C" fn(*const c_char),
    free_offline_stream: unsafe extern "C" fn(Handle),
    free_offline: unsafe extern "C" fn(Handle),
    new_online: unsafe extern "C" fn(*const OnlineConfig) -> Handle,
    online_stream: unsafe extern "C" fn(Handle) -> Handle,
    online_accept: Accept,
    online_finish: unsafe extern "C" fn(Handle),
    online_ready: unsafe extern "C" fn(Handle, Handle) -> i32,
    online_decode: unsafe extern "C" fn(Handle, Handle),
    online_result: unsafe extern "C" fn(Handle, Handle) -> *const c_char,
    free_online_result: unsafe extern "C" fn(*const c_char),
    free_online_stream: unsafe extern "C" fn(Handle),
    free_online: unsafe extern "C" fn(Handle),
}

fn open(file: &Path) -> std::result::Result<Library, libloading::Error> {
    // SAFETY: kitaplığın yükleme kodu yalnız kendi genel değişkenlerini kurar.
    #[cfg(windows)]
    unsafe {
        use libloading::os::windows::{Library as Dll, LOAD_WITH_ALTERED_SEARCH_PATH};
        // Bağımlılıklar kitaplığın kendi klasöründe aranır: Windows'un
        // System32'sinde de (eski) bir onnxruntime.dll vardır.
        Dll::load_with_flags(file, LOAD_WITH_ALTERED_SEARCH_PATH).map(Library::from)
    }
    #[cfg(not(windows))]
    unsafe {
        Library::new(file)
    }
}

impl Api {
    fn load(dir: &Path) -> Result<Self> {
        let fail = |e: libloading::Error| Error::Backend(format!("{}: {e}", dir.display()));
        let runtime = open(&dir.join(FILES[0])).map_err(fail)?;
        let lib = open(&dir.join(FILES[1])).map_err(fail)?;
        // Boşaltılan kitaplığın iş parçacıkları süreci çökertebilir.
        std::mem::forget(runtime);
        let lib: &'static Library = Box::leak(Box::new(lib));
        macro_rules! find {
            ($name:literal) => {
                // SAFETY: imza, 2.0.4 sürümünün c-api.h dosyasındakidir.
                *unsafe { lib.get(concat!($name, "\0").as_bytes()) }.map_err(fail)?
            };
        }
        let version: unsafe extern "C" fn() -> *const c_char = find!("SherpaOnnxGetVersionStr");
        // SAFETY: durağan, sıfırla biten bir dizi döner.
        let version = unsafe { CStr::from_ptr(version()) }.to_string_lossy();
        if version != VERSION {
            let text = format!("sherpa-onnx {VERSION} gerekiyor, bulunan {version}");
            return Err(Error::Backend(text));
        }
        Ok(Self {
            new_offline: find!("SherpaOnnxCreateOfflineRecognizer"),
            offline_stream: find!("SherpaOnnxCreateOfflineStream"),
            offline_accept: find!("SherpaOnnxAcceptWaveformOffline"),
            offline_decode: find!("SherpaOnnxDecodeOfflineStream"),
            offline_result: find!("SherpaOnnxGetOfflineStreamResultAsJson"),
            free_offline_result: find!("SherpaOnnxDestroyOfflineStreamResultJson"),
            free_offline_stream: find!("SherpaOnnxDestroyOfflineStream"),
            free_offline: find!("SherpaOnnxDestroyOfflineRecognizer"),
            new_online: find!("SherpaOnnxCreateOnlineRecognizer"),
            online_stream: find!("SherpaOnnxCreateOnlineStream"),
            online_accept: find!("SherpaOnnxOnlineStreamAcceptWaveform"),
            online_finish: find!("SherpaOnnxOnlineStreamInputFinished"),
            online_ready: find!("SherpaOnnxIsOnlineStreamReady"),
            online_decode: find!("SherpaOnnxDecodeOnlineStream"),
            online_result: find!("SherpaOnnxGetOnlineStreamResultAsJson"),
            free_online_result: find!("SherpaOnnxDestroyOnlineStreamResultJson"),
            free_online_stream: find!("SherpaOnnxDestroyOnlineStream"),
            free_online: find!("SherpaOnnxDestroyOnlineRecognizer"),
        })
    }
}

/// Bir modelin dosyaları. Kitaplık eksik dosyada süreci kapatır; bu yüzden
/// önce burada bakılır.
struct Files([CString; 4]);

impl Files {
    fn find(dir: &Path) -> Result<Self> {
        let find = |names: &[&str]| -> Result<CString> {
            let paths = names.iter().map(|n| dir.join(n));
            let file = paths
                .filter(|p| p.metadata().is_ok_and(|m| m.is_file() && m.len() > 0))
                .next()
                .ok_or_else(|| Error::Backend(format!("{}: {} yok", dir.display(), names[0])))?;
            let text = file.to_str().map(CString::new);
            match text {
                Some(Ok(path)) => Ok(path),
                _ => Err(Error::Backend(format!("{}: yol okunamadı", file.display()))),
            }
        };
        Ok(Self([
            find(&["encoder.int8.onnx", "encoder.onnx"])?,
            find(&["decoder.onnx"])?,
            find(&["joiner.int8.onnx", "joiner.onnx"])?,
            find(&["tokens.txt"])?,
        ]))
    }

    fn model(&self) -> Transducer {
        Transducer {
            encoder: self.0[0].as_ptr(),
            decoder: self.0[1].as_ptr(),
            joiner: self.0[2].as_ptr(),
        }
    }
}

/// Kitaplığın bulunduğu klasör: programın yanında ya da model klasöründe.
pub fn library_dir(models: &Path) -> Option<PathBuf> {
    let program = std::env::current_exe().ok();
    let program = program.as_deref().and_then(Path::parent);
    let near = program.map(|d| [d.join("kutuphane"), d.to_path_buf()]);
    near.into_iter()
        .flatten()
        .chain([models.join("kutuphane")])
        .find(|d| FILES.iter().all(|f| d.join(f).is_file()))
}

/// Model klasöründe iki dinleyenin de dosyaları var mı?
pub fn complete(models: &Path) -> Result<()> {
    Files::find(&models.join("oayk"))?;
    Files::find(&models.join("kroko")).map(|_| ())
}

pub struct TwoZipformers {
    api: Api,
    offline: Handle,
    online: Handle,
}

// SAFETY: tanıyıcılar iş parçacığına bağlı değildir; `&mut self` aynı anda tek
// kullanım sağlar.
unsafe impl Send for TwoZipformers {}

impl TwoZipformers {
    /// `models`: içinde `oayk/` (çevrimdışı) ve `kroko/` (akan) olan klasör.
    pub fn load(library: &Path, models: &Path, threads: i32) -> Result<Self> {
        let (oayk, kroko) = (
            Files::find(&models.join("oayk"))?,
            Files::find(&models.join("kroko"))?,
        );
        let api = Api::load(library)?;
        let (rate, features) = (SAMPLE_RATE as i32, 80);
        let offline = OfflineConfig {
            sample_rate: rate,
            feature_dim: features,
            model: oayk.model(),
            _other_models: [0; 9],
            tokens: oayk.0[3].as_ptr(),
            num_threads: threads,
            debug: 0,
            provider: c"cpu".as_ptr(),
            _more_models: [0; 52],
            decoding_method: c"greedy_search".as_ptr(),
            _rest: [0; 11],
        };
        let online = OnlineConfig {
            sample_rate: rate,
            feature_dim: features,
            model: kroko.model(),
            _other_models: [0; 3],
            tokens: kroko.0[3].as_ptr(),
            num_threads: threads,
            provider: c"cpu".as_ptr(),
            debug: 0,
            _more_models: [0; 8],
            decoding_method: c"greedy_search".as_ptr(),
            _rest: [0; 15],
        };
        let mut out = Self {
            api,
            offline: ptr::null(),
            online: ptr::null(),
        };
        // SAFETY: ayarlar ve gösterdikleri diziler çağrı boyunca yaşar.
        unsafe {
            out.offline = (out.api.new_offline)(&offline);
            out.online = (out.api.new_online)(&online);
        }
        if out.offline.is_null() || out.online.is_null() {
            return Err(Error::Backend("oylama modelleri açılamadı".into()));
        }
        Ok(out)
    }

    fn hear_offline(&self, samples: &[f32]) -> String {
        let api = &self.api;
        // SAFETY: tanıyıcı `self` boyunca geçerlidir; akış burada kapanır.
        unsafe {
            let stream = (api.offline_stream)(self.offline);
            (api.offline_accept)(
                stream,
                SAMPLE_RATE as i32,
                samples.as_ptr(),
                samples.len() as i32,
            );
            (api.offline_decode)(self.offline, stream);
            let text = take_text((api.offline_result)(stream), api.free_offline_result);
            (api.free_offline_stream)(stream);
            text
        }
    }

    fn hear_online(&self, samples: &[f32]) -> String {
        let api = &self.api;
        // Son sözcüğün çıkması için bir saniye sessizlik.
        let silence = vec![0.0f32; SAMPLE_RATE as usize];
        // SAFETY: tanıyıcı `self` boyunca geçerlidir; akış burada kapanır.
        unsafe {
            let stream = (api.online_stream)(self.online);
            for part in [samples, &silence] {
                let n = part.len() as i32;
                (api.online_accept)(stream, SAMPLE_RATE as i32, part.as_ptr(), n);
            }
            (api.online_finish)(stream);
            while (api.online_ready)(self.online, stream) != 0 {
                (api.online_decode)(self.online, stream);
            }
            let text = take_text(
                (api.online_result)(self.online, stream),
                api.free_online_result,
            );
            (api.free_online_stream)(stream);
            text
        }
    }
}

impl Drop for TwoZipformers {
    fn drop(&mut self) {
        // SAFETY: tanıyıcılar bir kez kapatılır; boş olan atlanır.
        unsafe {
            if !self.offline.is_null() {
                (self.api.free_offline)(self.offline);
            }
            if !self.online.is_null() {
                (self.api.free_online)(self.online);
            }
        }
    }
}

/// Sonucun `text` alanı; dizi kitaplığa geri verilir.
///
/// # Safety
/// `json`, `free` ile bırakılacak, sıfırla biten bir dizi ya da boş olmalıdır.
unsafe fn take_text(json: *const c_char, free: unsafe extern "C" fn(*const c_char)) -> String {
    if json.is_null() {
        return String::new();
    }
    let value: Option<serde_json::Value> =
        serde_json::from_slice(CStr::from_ptr(json).to_bytes()).ok();
    free(json);
    let text = value.as_ref().and_then(|v| v["text"].as_str());
    text.unwrap_or_default().to_string()
}

/// Uzun cümlenin bölüneceği örnek: aralığın en sessiz 0,2 saniyesinin ortası.
fn quietest_cut(samples: &[f32]) -> usize {
    let rate = SAMPLE_RATE as usize;
    let (window, step) = (rate / 5, rate / 100);
    let energy = |at: &usize| -> f32 { samples[*at..at + window].iter().map(|x| x * x).sum() };
    (CUT.start * rate..CUT.end * rate - window)
        .step_by(step)
        .map(|at| (energy(&at), at))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(CUT.end * rate, |(_, at)| at + window / 2)
}

fn words(text: &str) -> Vec<Word> {
    let words = text.split_whitespace();
    words.map(|w| Word::new(w, 0.0, 0.0)).collect()
}

impl Listeners for TwoZipformers {
    fn hear(&mut self, samples: &[f32]) -> Result<Heard> {
        let mut whole = Vec::new();
        let mut rest = samples;
        while rest.len() > LONGEST * SAMPLE_RATE as usize {
            let (part, after) = rest.split_at(quietest_cut(rest));
            whole.push(self.hear_offline(part));
            rest = after;
        }
        whole.push(self.hear_offline(rest));
        Ok(Heard {
            first: words(&whole.join(" ")),
            second: words(&self.hear_online(samples)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_sentence_is_cut_where_it_is_quiet() {
        let rate = SAMPLE_RATE as usize;
        let mut samples = vec![0.5f32; 35 * rate];
        samples[21 * rate..21 * rate + rate / 2].fill(0.0);
        let cut = quietest_cut(&samples);
        assert!((21 * rate..=21 * rate + rate / 2).contains(&cut), "{cut}");
    }

    #[test]
    fn missing_files_are_reported_instead_of_opened() {
        let dir = std::env::temp_dir().join("cibs-oylama-yok");
        assert!(complete(&dir).is_err());
        assert!(TwoZipformers::load(&dir, &dir, 1).is_err());
    }
}
