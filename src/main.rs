use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};
use serde::Deserialize;
use tracing_subscriber::EnvFilter;

use qwen3_asr::audio::{self, SAMPLE_RATE};
use qwen3_asr::config::language_code;
use qwen3_asr::engine::load::EngineArgs;
use qwen3_asr::live::clock::Clock;
use qwen3_asr::live::event::{EventKind, LiveEvent};
use qwen3_asr::live::session::{run_file, Engines, LiveSession, Msg, SessionConfig};
use qwen3_asr::offline;

#[derive(Debug, Parser)]
#[command(
    name = "cibs",
    about = "CİBS (CİB Simultane) — yerel yazıya dökme ve anlık çeviri",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Eski kullanım: `cibs MODEL SES [--translate-to tr --translator-dir ...]`.
    #[command(flatten)]
    file: FileArgs,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Bir WAV dosyasını konuşma hızında, canlı yayınmış gibi çevirir.
    LiveFile(LiveFileArgs),
    /// Sınav: bütün cümle dosyaları (sim/exam/INTERFACE.md, `offline`).
    Offline(JobArgs),
    /// Sınav: metinden metne çeviri (`mt`).
    Mt(JobArgs),
    /// Sınav: canlı konuşmalar (`stream`).
    Stream(StreamArgs),
}

#[derive(Debug, Args)]
struct FileArgs {
    /// Konuşma tanıma modeli (GGUF dosyası ya da Mac'te model klasörü).
    model_dir: Option<PathBuf>,

    /// Yazıya dökülecek ses dosyası. `--live` ile verilmez.
    audio: Option<PathBuf>,

    /// Mikrofonu dinle.
    #[arg(long)]
    live: bool,

    /// `--live` için ses aygıtı (ffmpeg adı ya da numarası).
    #[arg(long)]
    device: Option<String>,

    /// Konuşma dili (`tr`, `en`, ...). Verilmezse model algılar.
    #[arg(long, short)]
    language: Option<String>,

    /// Çeviri dilleri, virgülle (`en,ar`).
    #[arg(long, value_delimiter = ',')]
    translate_to: Vec<String>,

    #[command(flatten)]
    engine: EngineArgs,
}

#[derive(Debug, Args)]
struct LiveFileArgs {
    /// Ses dosyası.
    wav: PathBuf,

    /// Konuşma dili; verilmezse model algılar.
    #[arg(long)]
    from: Option<String>,

    /// Çeviri dilleri, virgülle.
    #[arg(long, value_delimiter = ',')]
    to: Vec<String>,

    /// Olayların yazılacağı dosya; verilmezse yalnız ekrana yazılır.
    #[arg(long)]
    jsonl: Option<PathBuf>,

    #[command(flatten)]
    live: LiveArgs,

    #[command(flatten)]
    engine: EngineArgs,
}

#[derive(Debug, Args)]
struct LiveArgs {
    /// Boş beklemeleri atla (hesap süreleri aynen sayılır).
    #[arg(long)]
    simulated: bool,

    /// Toplantının ad ve terim listesi (dosya; her satırda bir ad ya da
    /// `ad = İngilizce karşılık`).
    #[arg(long)]
    names: Option<PathBuf>,

    /// Cümle bitmeden taslak çeviri üretme.
    #[arg(long)]
    no_drafts: bool,
}

#[derive(Debug, Args)]
struct JobArgs {
    #[arg(long)]
    jobs: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[command(flatten)]
    engine: EngineArgs,
}

#[derive(Debug, Args)]
struct StreamArgs {
    #[arg(long)]
    jobs: PathBuf,
    #[arg(long)]
    out_dir: PathBuf,
    #[command(flatten)]
    live: LiveArgs,
    #[command(flatten)]
    engine: EngineArgs,
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,transcribe_cpp=warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let result = match cli.command {
        None if cli.file.live => run_microphone(cli.file),
        None => run_transcription(cli.file),
        Some(Command::LiveFile(a)) => run_live_file(a),
        Some(Command::Offline(a)) => run_offline_jobs(a),
        Some(Command::Mt(a)) => run_mt_jobs(a),
        Some(Command::Stream(a)) => run_stream_jobs(a),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hata: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn codes(languages: &[String]) -> anyhow::Result<Vec<String>> {
    languages
        .iter()
        .map(|l| Ok(language_code(l)?.to_string()))
        .collect()
}

fn session_config(
    from: Option<&str>,
    to: &[String],
    live: Option<&LiveArgs>,
) -> anyhow::Result<SessionConfig> {
    Ok(SessionConfig {
        language: from.map(language_code).transpose()?.map(str::to_string),
        targets: codes(to)?,
        drafts: live.is_none_or(|l| !l.no_drafts),
        names: match live.and_then(|l| l.names.as_ref()) {
            Some(p) => std::fs::read_to_string(p)
                .map_err(|e| anyhow::anyhow!("{} okunamadı: {e}", p.display()))?,
            None => String::new(),
        },
        ..SessionConfig::default()
    })
}

/// Eski biçimdeki ilk konumsal bağımsız değişkeni `--asr` yerine geçirir.
fn engine_with_model(mut args: FileArgs) -> anyhow::Result<(Engines, FileArgs)> {
    if args.engine.asr.is_some() && args.audio.is_none() {
        // `cibs --asr model.gguf ses.wav`: tek konumsal değer ses dosyasıdır.
        args.audio = args.model_dir.take();
    } else if let Some(m) = args.model_dir.take() {
        args.engine.asr = Some(m);
    }
    if !args.translate_to.is_empty() && args.engine.mt.is_none() && args.engine.models.is_none() {
        anyhow::bail!("--translate-to için --mt (ya da --models) gerekli");
    }
    Ok((args.engine.load()?, args))
}

fn run_transcription(args: FileArgs) -> anyhow::Result<()> {
    let (engines, args) = engine_with_model(args)?;
    let path = args
        .audio
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("ses dosyası gerekli (ya da --live)"))?;
    let pcm = audio::decode_file(path)?;
    let t0 = Instant::now();
    let mut rec = offline::transcribe(&engines, &pcm, args.language.as_deref())?;
    tracing::info!(
        language = rec.language.as_deref().unwrap_or("?"),
        audio_s = format!("{:.1}", rec.duration),
        elapsed_s = format!("{:.1}", t0.elapsed().as_secs_f64()),
        "yazıya döküldü"
    );
    if rec.truncated {
        eprintln!("uyarı: kaydın bir bölümünü model bitiremedi, metin eksik olabilir");
    }
    println!("{}", rec.text());
    let targets = codes(&args.translate_to)?;
    offline::translate(&engines, &mut rec, &targets)?;
    for t in &targets {
        println!("--- {t} ---\n{}", rec.translation(t));
    }
    Ok(())
}

/// Olayları uçbirimde gösterir: taslak satır yerinde yenilenir, kesin satır kalır.
fn print_event(e: &LiveEvent) {
    let mut out = std::io::stdout().lock();
    let _ = match e.kind {
        EventKind::Partial => {
            let tail: String = {
                let n = e.src.chars().count();
                e.src.chars().skip(n.saturating_sub(100)).collect()
            };
            write!(out, "\r\x1b[2K\x1b[2m{tail}\x1b[0m")
        }
        EventKind::Final if e.unsure => {
            writeln!(out, "\r\x1b[2K{}  [anlaşılamadı, çevrilmedi]", e.src)
        }
        EventKind::Final if e.tr.is_empty() => writeln!(out, "\r\x1b[2K{}", e.src),
        EventKind::Final => {
            let fixed = if e.corrected { "[düzeltildi] " } else { "" };
            let mut r = write!(out, "\r\x1b[2K{fixed}");
            for (lang, text) in &e.tr {
                let mark = |langs: &[String], text| match langs.contains(lang) {
                    true => text,
                    false => "",
                };
                r = writeln!(
                    out,
                    "  {lang} → {text}{}{}",
                    mark(&e.check, "  [sayıyı denetleyin]"),
                    mark(&e.check_names, "  [kişi adını denetleyin]")
                );
            }
            if !e.doubtful.is_empty() {
                r = writeln!(
                    out,
                    "  [yanlış duyulmuş olabilir: {}]",
                    e.doubtful.join(", ")
                );
            }
            r
        }
    };
    let _ = out.flush();
}

fn run_microphone(args: FileArgs) -> anyhow::Result<()> {
    let (engines, args) = engine_with_model(args)?;
    let cfg = session_config(args.language.as_deref(), &args.translate_to, None)?;
    let mut session = LiveSession::new(engines, cfg, Clock::real());
    let sender = session.sender();
    let mut child = spawn_microphone(args.device.as_deref())?;
    let mut stdout = child.stdout.take().expect("stdout piped");
    std::thread::spawn(move || {
        let mut block = vec![0u8; SAMPLE_RATE as usize / 10 * 4];
        while stdout.read_exact(&mut block).is_ok() {
            if sender.send(Msg::Audio(audio::f32le(&block))).is_err() {
                return;
            }
        }
        let _ = sender.send(Msg::Stop);
    });
    eprintln!("mikrofon dinleniyor (bitirmek için Ctrl+C)...");
    while !session.finished() {
        session.pump(Duration::from_millis(200));
        for e in session.take_events() {
            print_event(&e);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
    match session.error.take() {
        Some(e) => Err(e.into()),
        None => anyhow::bail!("mikrofon akışı kapandı (ffmpeg sonlandı)"),
    }
}

/// Mikrofonu ffmpeg ile 16 kHz tek kanal f32le olarak okur.
fn spawn_microphone(device: Option<&str>) -> anyhow::Result<std::process::Child> {
    let (format, input) = if cfg!(target_os = "macos") {
        ("avfoundation", format!(":{}", device.unwrap_or("0")))
    } else if cfg!(windows) {
        let name = device.ok_or_else(|| {
            anyhow::anyhow!(
                "Windows'ta --device \"<mikrofon adı>\" gerekli; listelemek için: \
                 ffmpeg -list_devices true -f dshow -i dummy"
            )
        })?;
        ("dshow", format!("audio={name}"))
    } else {
        ("pulse", device.unwrap_or("default").to_string())
    };
    std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-f", format, "-i", &input])
        .args([
            "-ac",
            "1",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-f",
            "f32le",
            "pipe:1",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| anyhow::anyhow!("ffmpeg başlatılamadı: {e}"))
}

fn run_live_file(args: LiveFileArgs) -> anyhow::Result<()> {
    let engines = args.engine.load()?;
    let cfg = session_config(args.from.as_deref(), &args.to, Some(&args.live))?;
    let id = args
        .wav
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let mut out = match &args.jsonl {
        Some(p) => Some(open_events(p, &id, args.live.simulated)?),
        None => None,
    };
    let pcm = audio::decode_file(&args.wav)?;
    engines.warm_up(cfg.language.as_deref(), &cfg.targets);
    run_file(&engines, cfg, clock(&args.live), &pcm, |e| {
        print_event(&e);
        if let Some(out) = &mut out {
            write_line(out, &e)?;
        }
        Ok(())
    })?;
    Ok(())
}

fn clock(live: &LiveArgs) -> Clock {
    if live.simulated {
        Clock::simulated()
    } else {
        Clock::real()
    }
}

type Out = BufWriter<std::fs::File>;

fn write_line(out: &mut Out, v: &impl serde::Serialize) -> qwen3_asr::Result<()> {
    let line = serde_json::to_string(v)?;
    writeln!(out, "{line}")
        .and_then(|()| out.flush())
        .map_err(|e| qwen3_asr::Error::io("çıktı dosyası", e))
}

fn open_events(path: &Path, id: &str, simulated: bool) -> anyhow::Result<Out> {
    let mut out = BufWriter::new(std::fs::File::create(path)?);
    let clock = if simulated { "simulated" } else { "real" };
    write_line(
        &mut out,
        &serde_json::json!({"type": "header", "id": id, "clock": clock}),
    )?;
    Ok(out)
}

#[derive(Debug, Deserialize)]
struct Job {
    id: String,
    #[serde(default)]
    wav: PathBuf,
    #[serde(default)]
    text: String,
    src: String,
    #[serde(default)]
    tgt: Vec<String>,
}

fn read_jobs(path: &Path) -> anyhow::Result<Vec<Job>> {
    let file = std::fs::File::open(path)
        .map_err(|e| anyhow::anyhow!("{} açılamadı: {e}", path.display()))?;
    BufReader::new(file)
        .lines()
        .filter(|l| l.as_ref().map_or(true, |l| !l.trim().is_empty()))
        .map(|l| Ok(serde_json::from_str(&l?)?))
        .collect()
}

fn run_offline_jobs(args: JobArgs) -> anyhow::Result<()> {
    let jobs = read_jobs(&args.jobs)?;
    let engines = args.engine.load()?;
    let mut out = BufWriter::new(std::fs::File::create(&args.out)?);
    for job in jobs {
        let pcm = audio::decode_file(&job.wav)?;
        let targets = codes(&job.tgt)?;
        let t0 = Instant::now();
        let mut rec = offline::transcribe(&engines, &pcm, Some(&job.src))?;
        offline::translate(&engines, &mut rec, &targets)?;
        let proc_s = t0.elapsed().as_secs_f64();
        let tr: serde_json::Map<_, _> = targets
            .iter()
            .map(|t| (t.clone(), rec.translation(t).into()))
            .collect();
        write_line(
            &mut out,
            &serde_json::json!({"id": job.id, "src": rec.text(), "tr": tr, "proc_s": proc_s}),
        )?;
    }
    Ok(())
}

fn run_mt_jobs(args: JobArgs) -> anyhow::Result<()> {
    let jobs = read_jobs(&args.jobs)?;
    let engines = args.engine.load_translation()?;
    let mut out = BufWriter::new(std::fs::File::create(&args.out)?);
    for job in jobs {
        let source = language_code(&job.src)?;
        let t0 = Instant::now();
        let mut tr = serde_json::Map::new();
        let (mut src, mut check, mut names) = (String::new(), Vec::new(), Vec::new());
        for t in codes(&job.tgt)? {
            let out = offline::translate_long(&engines, &job.text, source, &t)?;
            if out.check {
                check.push(t.clone());
            }
            if out.check_names {
                names.push(t.clone());
            }
            src = out.src;
            tr.insert(t, out.text.into());
        }
        let proc_s = t0.elapsed().as_secs_f64();
        write_line(
            &mut out,
            &serde_json::json!({
                "id": job.id, "src": src, "tr": tr, "check": check,
                "check_names": names, "proc_s": proc_s
            }),
        )?;
    }
    Ok(())
}

fn run_stream_jobs(args: StreamArgs) -> anyhow::Result<()> {
    let jobs = read_jobs(&args.jobs)?;
    let engines = args.engine.load()?;
    std::fs::create_dir_all(&args.out_dir)?;
    for job in jobs {
        let pcm = audio::decode_file(&job.wav)?;
        let path = args.out_dir.join(format!("{}.jsonl", job.id));
        let mut out = open_events(&path, &job.id, args.live.simulated)?;
        let cfg = session_config(Some(&job.src), &job.tgt, Some(&args.live))?;
        engines.warm_up(cfg.language.as_deref(), &cfg.targets);
        run_file(&engines, cfg, clock(&args.live), &pcm, |e| {
            write_line(&mut out, &e)
        })?;
        tracing::info!(id = %job.id, "tamam");
    }
    Ok(())
}
