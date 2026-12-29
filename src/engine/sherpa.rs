//! Biten Türkçe cümleyi yeniden dinleyen iki küçük model: sherpa-onnx 2.0.4
//! (Apache-2.0) ile çalışan iki Zipformer. Kitaplık çalışırken, yalnız bu iş
//! için yüklenir; derlemeye bağlanmaz ve hiçbir zaman ağdan indirilmez.
//! Bulunamazsa oylama kapalı kalır, gerisi etkilenmez.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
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

/// ONNX Runtime, işlemcide AMX görünce izin almadan kullanır; izinsiz ilk AMX
/// komutu süreci kapatır (Windows'ta izni süreç kendisi ister). Yalnız yeni Xeon
/// işlemcilerde AMX vardır.
#[cfg(all(windows, target_arch = "x86_64"))]
fn amx_allowed() -> bool {
    use std::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    const TILES: u64 = 0b11 << 17;
    // SAFETY: XGETBV yalnız OSXSAVE varken çalıştırılır; işlevin imzası winbase.h'dedir.
    unsafe {
        let amx = __cpuid(0).eax >= 7
            && __cpuid_count(7, 0).edx & (1 << 24) != 0
            && __cpuid(1).ecx & (1 << 27) != 0
            && _xgetbv(0) & TILES == TILES;
        if !amx {
            return true;
        }
        let Ok(kernel) = libloading::os::windows::Library::open_already_loaded("kernel32.dll")
        else {
            return false;
        };
        kernel
            .get::<unsafe extern "system" fn(u64) -> i32>(b"EnableProcessOptionalXStateFeatures\0")
            .is_ok_and(|enable| enable(1 << 18) != 0)
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn amx_allowed() -> bool {
    true
}

impl Api {
    fn load(dir: &Path) -> Result<Self> {
        if !amx_allowed() {
            return Err(Error::Backend(
                "işlemcinin AMX birimine izin alınamadı".into(),
            ));
        }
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

/// ONNX dosyası (protobuf) en dış düzeyde baştan sona okunabiliyor mu? Yarım
/// inmiş dosyada son alan dosyanın sonunu aşar. İçerik okunmaz, atlanır.
fn whole_onnx(file: &mut (impl Read + Seek)) -> std::io::Result<bool> {
    let end = file.seek(SeekFrom::End(0))?;
    file.rewind()?;
    let mut at = 0u64;
    let number = |file: &mut dyn Read, at: &mut u64| -> std::io::Result<u64> {
        let (mut value, mut byte) = (0u64, [0x80u8]);
        for shift in (0..64).step_by(7) {
            file.read_exact(&mut byte)?;
            *at += 1;
            value |= u64::from(byte[0] & 0x7f) << shift;
            if byte[0] < 0x80 {
                return Ok(value);
            }
        }
        Err(std::io::ErrorKind::InvalidData.into())
    };
    while at < end {
        match number(file, &mut at)? & 7 {
            0 => drop(number(file, &mut at)?),
            2 => {
                let length = number(file, &mut at)?;
                at = at.saturating_add(length);
                file.seek(SeekFrom::Start(at.min(end)))?;
            }
            _ => return Ok(false),
        }
    }
    Ok(end > 0 && at == end)
}

/// ONNX dosyasının sonundaki `vocab_size` bilgisi.
fn vocabulary_size(decoder: &[u8]) -> Option<usize> {
    const KEY: &[u8] = b"vocab_size\x12"; // ardından uzunluk ve rakamlar
    let at = decoder.windows(KEY.len()).rposition(|w| w == KEY)? + KEY.len();
    let digits = decoder.get(at + 1..at + 1 + usize::from(*decoder.get(at)?))?;
    std::str::from_utf8(digits).ok()?.parse().ok()
}

/// Parça listesi modelin beklediği uzunlukta ve sırasında mı?
fn whole_tokens(text: &[u8], size: Option<usize>) -> bool {
    let Ok(text) = std::str::from_utf8(text) else {
        return false;
    };
    let number = |line: &str| line.split_whitespace().last()?.parse::<usize>().ok();
    let count = text.lines().count();
    let ordered = text.lines().enumerate().all(|(i, l)| number(l) == Some(i));
    ordered && count > 0 && size.map_or(true, |size| size == count)
}

/// Dosyaların boyutu yazılı listeyle (`boyutlar.txt`, `wc -c` biçiminde)
/// tutuyor mu? Listede olmayan dosyaya bakılmaz.
fn listed_size(list: &str, name: &str) -> Option<u64> {
    list.lines().find_map(|line| {
        let (size, file) = line.trim().split_once(char::is_whitespace)?;
        (file.trim() == name).then(|| size.parse().ok()).flatten()
    })
}

/// Dosya sağlam mı? Okunamayan dosya sağlam sayılmaz.
fn whole_file(dir: &Path, path: &Path, name: &str, size: Option<u64>) -> std::io::Result<bool> {
    if size.is_some_and(|s| path.metadata().map_or(true, |m| m.len() != s)) {
        return Ok(false);
    }
    if name == "tokens.txt" {
        let vocabulary = vocabulary_size(&std::fs::read(dir.join("decoder.onnx"))?);
        return Ok(whole_tokens(&std::fs::read(path)?, vocabulary));
    }
    whole_onnx(&mut BufReader::new(File::open(path)?))
}

/// Yarım inmiş ya da bozuk dosyada kitaplık bütün programı kapatabilir; bu
/// yüzden dosyalar ona verilmeden önce denetlenir.
fn undamaged(dir: &Path, files: &[CString; 4]) -> Result<()> {
    let sizes = std::fs::read_to_string(dir.join("boyutlar.txt")).unwrap_or_default();
    for file in files {
        let path = Path::new(file.to_str().unwrap_or_default());
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !whole_file(dir, path, name, listed_size(&sizes, name)).unwrap_or(false) {
            let message = format!("{}: dosya bozuk ya da yarım", path.display());
            return Err(Error::Backend(message));
        }
    }
    Ok(())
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
        let files = [
            find(&["encoder.int8.onnx", "encoder.onnx"])?,
            find(&["decoder.onnx"])?,
            find(&["joiner.int8.onnx", "joiner.onnx"])?,
            find(&["tokens.txt"])?,
        ];
        undamaged(dir, &files)?;
        Ok(Self(files))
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

    /// En küçük ONNX benzeri dosya: sürüm, gövde, `vocab_size` bilgisi.
    fn small_onnx() -> Vec<u8> {
        let mut file = vec![0x08, 0x08, 0x3a, 0xac, 0x02]; // gövde 300 bayt
        file.extend([7; 300]);
        file.extend(b"\x72\x0f\x0a\x0avocab_size\x12\x013");
        file
    }

    #[test]
    fn a_truncated_file_never_reaches_the_library() {
        let dir = std::env::temp_dir().join(format!("cibs-yarim-{}", std::process::id()));
        for model in ["oayk", "kroko"] {
            std::fs::create_dir_all(dir.join(model)).unwrap();
        }
        let write = |file: &str, data: &[u8]| std::fs::write(dir.join(file), data).unwrap();
        let (model, tokens) = (small_onnx(), "<blk> 0\r\n▁a 1\r\nb 2\r\n".as_bytes());
        let healthy = || {
            for m in ["oayk", "kroko"] {
                for file in ["encoder.int8.onnx", "decoder.onnx", "joiner.onnx"] {
                    write(&format!("{m}/{file}"), &model);
                }
                write(&format!("{m}/tokens.txt"), tokens);
            }
        };
        healthy();
        assert!(complete(&dir).is_ok());
        for cut in [0, 1, 9, 10, 17, 18, tokens.len() - 3] {
            write("kroko/tokens.txt", &tokens[..cut]);
            assert!(complete(&dir).is_err(), "tokens {cut}");
            assert!(TwoZipformers::load(&dir, &dir, 1).is_err());
        }
        healthy();
        for file in ["encoder.int8.onnx", "decoder.onnx", "joiner.onnx"] {
            for cut in [1, 4, 200, model.len() - 1] {
                write(&format!("oayk/{file}"), &model[..cut]);
                assert!(complete(&dir).is_err(), "{file} {cut}");
            }
            healthy();
        }
        // Yazılı boyut varsa o da tutmalıdır.
        let size = model.len();
        write(
            "oayk/boyutlar.txt",
            format!("  {size} joiner.onnx\n").as_bytes(),
        );
        assert!(complete(&dir).is_ok());
        write(
            "oayk/boyutlar.txt",
            format!("  {} joiner.onnx\n", size + 1).as_bytes(),
        );
        assert!(complete(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_files_are_reported_instead_of_opened() {
        let dir = std::env::temp_dir().join("cibs-oylama-yok");
        assert!(complete(&dir).is_err());
        assert!(TwoZipformers::load(&dir, &dir, 1).is_err());
    }
}
