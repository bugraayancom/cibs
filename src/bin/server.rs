use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Multipart, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, mpsc};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use qwen3_asr::audio;
use qwen3_asr::config::language_code;
use qwen3_asr::engine::load::EngineArgs;
use qwen3_asr::formats::{self, Format};
use qwen3_asr::live::clock::Clock;
use qwen3_asr::live::event::{EventKind, LiveEvent};
use qwen3_asr::live::session::{Engines, LiveSession, Msg, SessionConfig};
use qwen3_asr::offline;

#[derive(Debug, Parser)]
#[command(
    name = "cibs-server",
    about = "CİBS (CİB Simultane) — yerel canlı çeviri sunucusu (OpenAI uyumlu API)"
)]
struct Args {
    #[command(flatten)]
    engine: EngineArgs,

    /// Dinlenecek adres. Salondaki dinleyiciler için 0.0.0.0 verin
    /// (o durumda --api-key önerilir).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Erişim anahtarı. Verilirse bütün uçlar (canlı akış dahil) ister:
    /// `Authorization: Bearer <anahtar>`, WebSocket için `?key=<anahtar>`.
    #[arg(long, env = "CIBS_API_KEY", hide_env_values = true)]
    api_key: Option<String>,

    /// Yüklenebilecek en büyük ses dosyası (MB).
    #[arg(long, default_value_t = 1024)]
    max_upload_mb: usize,

    /// Eski sürümlerle uyum için kabul edilir; artık uzunluk sınırı yok.
    #[arg(long, hide = true)]
    max_tokens: Option<usize>,

    /// `/v1/models` ucunun bildirdiği ad.
    #[arg(long, default_value = "cibs")]
    model_id: String,
}

struct AppState {
    engines: Engines,
    room: Room,
    api_key: Option<String>,
    model_id: String,
    /// Yalnız bu bilgisayardan erişilen kurulum (127.0.0.1).
    loopback: bool,
}

/// Arayüzde sunulan diller, önem sırasıyla.
const LANGUAGES: &[&str] = &[
    "tr", "en", "ar", "ru", "de", "fr", "es", "zh", "fa", "it", "pt", "ja", "ko",
];

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info,transcribe_cpp=warn")),
        )
        .init();

    let args = Args::parse();
    if args.max_tokens.is_some() {
        warn!("--max-tokens artık kullanılmıyor");
    }
    let addr: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    if !addr.ip().is_loopback() && args.api_key.is_none() {
        warn!("sunucu ağa açık ve --api-key verilmedi: ağdaki herkes dinleyebilir");
    }
    let engines = tokio::task::spawn_blocking(move || args.engine.load()).await??;
    info!(
        tanima = engines.asr.names(),
        ceviri = engines.mt.as_ref().map(|m| m.name()),
        "hazır"
    );

    let state = Arc::new(AppState {
        engines,
        room: Room::default(),
        api_key: args.api_key,
        model_id: args.model_id,
        loopback: addr.ip().is_loopback(),
    });
    info!(%addr, "dinleniyor");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app(state, args.max_upload_mb)).await?;
    Ok(())
}

fn app(state: Arc<AppState>, max_upload_mb: usize) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/dinle", get(index))
        .route("/logo.png", get(logo))
        .route("/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/models", get(list_models))
        .route(
            "/v1/audio/transcriptions",
            // axum'un öntanımlı 2 MB sınırı bir dakikalık WAV'a bile yetmez.
            post(transcribe).layer(DefaultBodyLimit::max(max_upload_mb << 20)),
        )
        .route("/v1/translate", post(translate_text))
        .route("/v1/live", get(live_ws))
        .route("/v1/listen", get(listen_ws))
        .with_state(state)
}

async fn health() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn index() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        include_str!("../../assets/index.html"),
    )
}

/// İletişim Başkanlığı logosu, ikilinin içinde.
async fn logo() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        include_bytes!("../../assets/logo.png").as_slice(),
    )
}

/// Arayüzün açılışta sorduğu bilgiler: hangi diller kullanılabilir.
async fn status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorize(&headers, None, &state)?;
    let mt = state.engines.mt.as_ref();
    let targets: Vec<&str> = LANGUAGES
        .iter()
        .copied()
        .filter(|t| mt.is_some_and(|m| LANGUAGES.iter().any(|s| m.supports(s, t))))
        .collect();
    Ok(Json(serde_json::json!({
        "sources": LANGUAGES
            .iter()
            .filter(|l| state.engines.asr.supports(Some(l)))
            .collect::<Vec<_>>(),
        "targets": targets,
        "auto_detect": state.engines.asr.supports(None),
        "live": state.room.active.load(Ordering::Relaxed),
    }))
    .into_response())
}

async fn list_models(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorize(&headers, None, &state)?;
    Ok(Json(serde_json::json!({
        "object": "list",
        "data": [{ "id": state.model_id, "object": "model", "owned_by": "local" }],
    }))
    .into_response())
}

// --- dosya yazıya dökme -------------------------------------------------------

#[derive(Default)]
struct TranscriptionRequest {
    file: Vec<u8>,
    filename: String,
    language: Option<String>,
    targets: Vec<String>,
    format: Option<Format>,
}

async fn read_form(mut multipart: Multipart) -> Result<TranscriptionRequest, ApiError> {
    let bad = |e: axum::extract::multipart::MultipartError| ApiError {
        status: e.status(),
        message: if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
            "dosya çok büyük (sunucu ayarı: --max-upload-mb)".into()
        } else {
            e.body_text()
        },
    };
    let mut req = TranscriptionRequest::default();
    while let Some(field) = multipart.next_field().await.map_err(bad)? {
        match field.name().unwrap_or("") {
            "file" => {
                req.filename = field.file_name().unwrap_or("audio.wav").to_string();
                req.file = field.bytes().await.map_err(bad)?.to_vec();
            }
            "language" => {
                let v = field.text().await.map_err(bad)?;
                if !v.trim().is_empty() {
                    req.language = Some(code(&v)?);
                }
            }
            "translate_to" => {
                let v = field.text().await.map_err(bad)?;
                for l in v.split(',').filter(|l| !l.trim().is_empty()) {
                    req.targets.push(code(l)?);
                }
            }
            "response_format" => {
                let v = field.text().await.map_err(bad)?;
                req.format = Some(v.parse().map_err(ApiError::bad_request)?);
            }
            _ => {}
        }
    }
    if req.file.is_empty() {
        return Err(ApiError::bad_request("`file` alanı eksik"));
    }
    Ok(req)
}

fn code(language: &str) -> Result<String, ApiError> {
    language_code(language)
        .map(str::to_string)
        .map_err(|e| ApiError::bad_request(e.to_string()))
}

async fn transcribe(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    authorize(&headers, None, &state)?;
    let req = read_form(multipart).await?;
    if !req.targets.is_empty() && state.engines.mt.is_none() {
        return Err(ApiError::bad_request(
            "çeviri modeli yüklü değil: sunucuyu --mt ile başlatın",
        ));
    }
    if state.room.active.load(Ordering::Relaxed) {
        return Err(ApiError {
            status: StatusCode::CONFLICT,
            message: "canlı oturum sürüyor; dosya, oturum bitince işlenebilir".into(),
        });
    }

    let engines = state.engines.clone();
    let format = req.format.unwrap_or(Format::Json);
    let targets = req.targets.clone();
    let t0 = Instant::now();
    let rec = blocking(move || {
        let pcm = audio::decode_bytes(&req.file, &req.filename)
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
        let mut rec = offline::transcribe(&engines, &pcm, req.language.as_deref())?;
        offline::translate(&engines, &mut rec, &req.targets)?;
        Ok(rec)
    })
    .await?;
    info!(
        audio_s = format!("{:.1}", rec.duration),
        elapsed_s = format!("{:.1}", t0.elapsed().as_secs_f64()),
        truncated = rec.truncated,
        "dosya yazıya döküldü"
    );
    Ok(render(&rec, format, &targets))
}

fn render(rec: &offline::Recording, format: Format, targets: &[String]) -> Response {
    let first = targets.first().map(String::as_str);
    let plain =
        |kind: &'static str, body: String| ([(header::CONTENT_TYPE, kind)], body).into_response();
    let translations: BTreeMap<&str, String> = targets
        .iter()
        .map(|t| (t.as_str(), rec.translation(t)))
        .collect();
    match format {
        Format::Text => plain(
            "text/plain; charset=utf-8",
            first.map_or_else(|| rec.text(), |t| rec.translation(t)),
        ),
        Format::Srt => plain(
            "application/x-subrip; charset=utf-8",
            formats::srt(rec, first),
        ),
        Format::Vtt => plain("text/vtt; charset=utf-8", formats::vtt(rec, first)),
        Format::Json | Format::VerboseJson => {
            let mut body = serde_json::json!({ "text": rec.text() });
            if let Some(t) = first {
                body["translation"] = translations[t].clone().into();
                body["translations"] = serde_json::json!(translations);
            }
            if rec.truncated {
                body["truncated"] = true.into();
            }
            if format == Format::VerboseJson {
                body["language"] = serde_json::json!(rec.language);
                body["duration"] = rec.duration.into();
                body["segments"] = rec
                    .lines
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        serde_json::json!({
                            "id": i, "start": l.start, "end": l.end,
                            "text": l.text, "translations": l.tr,
                        })
                    })
                    .collect();
            }
            Json(body).into_response()
        }
    }
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, ApiError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| ApiError::from(qwen3_asr::Error::Backend(e.to_string())))?
}

#[derive(Deserialize)]
struct TranslateRequest {
    text: String,
    target: String,
    /// Kaynak dil. Mac'teki dil modeli için isteğe bağlı, Firefox modelleri
    /// için zorunludur.
    #[serde(default)]
    source: Option<String>,
}

async fn translate_text(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<TranslateRequest>,
) -> Result<Response, ApiError> {
    authorize(&headers, None, &state)?;
    let target = code(&req.target)?;
    let source = match req.source.as_deref().filter(|s| !s.is_empty()) {
        Some(s) => code(s)?,
        None => String::new(),
    };
    let Some(mt) = &state.engines.mt else {
        return Err(ApiError::bad_request(
            "çeviri modeli yüklü değil: sunucuyu --mt ile başlatın",
        ));
    };
    if source != target && !mt.supports(&source, &target) {
        return Err(ApiError::bad_request(if source.is_empty() {
            "bu çeviri modeli için `source` (kaynak dil) gerekli".to_string()
        } else {
            format!("yüklü çeviri modeli {source} → {target} yönünü bilmiyor")
        }));
    }
    let engines = state.engines.clone();
    let out = blocking(move || {
        Ok(offline::translate_long(
            &engines, &req.text, &source, &target,
        )?)
    })
    .await?;
    Ok(Json(serde_json::json!({ "translation": out.text, "check": out.check, "check_names": out.check_names })).into_response())
}

// --- canlı oturum ---------------------------------------------------------------

/// Tek konuşmacı, çok dinleyici. Her dinleyici kendi dilini seçer; oturum,
/// istenen dillerin birleşimine çevirir.
struct Room {
    active: AtomicBool,
    inner: Mutex<RoomInner>,
    events: broadcast::Sender<Arc<RoomEvent>>,
}

#[derive(Default)]
struct RoomInner {
    session: Option<Sender<Msg>>,
    speaker_targets: Vec<String>,
    /// Dinleyicilerin dilleri (dil → kişi sayısı).
    listeners: BTreeMap<String, usize>,
    /// Sonradan bağlananlar için son kesin cümleler.
    recent: VecDeque<LiveEvent>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
enum RoomEvent {
    Live(LiveEvent),
    Reset {
        #[serde(rename = "type")]
        kind: &'static str,
    },
}

impl Default for Room {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            inner: Mutex::default(),
            events: broadcast::channel(1024).0,
        }
    }
}

impl RoomInner {
    fn targets(&self) -> Vec<String> {
        let mut all = self.speaker_targets.clone();
        for l in self.listeners.keys() {
            if !all.contains(l) {
                all.push(l.clone());
            }
        }
        all
    }

    fn update_session(&self) {
        if let Some(s) = &self.session {
            let _ = s.send(Msg::Targets(self.targets()));
        }
    }
}

impl Room {
    fn lock(&self) -> std::sync::MutexGuard<'_, RoomInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn publish(&self, e: &LiveEvent) {
        if e.kind == EventKind::Final {
            let mut inner = self.lock();
            // Düzeltilen satır yerinde kalır.
            match inner.recent.iter_mut().find(|r| r.seg == e.seg) {
                Some(old) => *old = e.clone(),
                None => inner.recent.push_back(e.clone()),
            }
            if inner.recent.len() > 50 {
                inner.recent.pop_front();
            }
        }
        let _ = self.events.send(Arc::new(RoomEvent::Live(e.clone())));
    }
}

/// Konuşmacı ayrılınca (hata dahil) odayı boşaltır.
struct SpeakerSeat(Arc<AppState>);

impl Drop for SpeakerSeat {
    fn drop(&mut self) {
        self.0.room.lock().session = None;
        self.0.room.active.store(false, Ordering::Release);
    }
}

#[derive(Deserialize)]
struct WsQuery {
    key: Option<String>,
    lang: Option<String>,
}

async fn live_ws(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<WsQuery>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    authorize(&headers, q.key.as_deref(), &state)?;
    check_origin(&headers, &state)?;
    Ok(ws.on_upgrade(move |socket| async move {
        info!("canlı oturum açıldı");
        if let Err(e) = live_session(state, socket).await {
            warn!(error = %e, "canlı oturum hatayla bitti");
        }
        info!("canlı oturum kapandı");
    }))
}

fn text(v: &impl Serialize) -> WsMessage {
    WsMessage::Text(serde_json::to_string(v).unwrap_or_default().into())
}

fn error_message(message: &str) -> WsMessage {
    text(&serde_json::json!({ "type": "error", "message": message }))
}

/// Canlı oturumun WebSocket protokolü.
///
/// İstemci → sunucu: ikili çerçevelerde ham PCM (16 kHz tek kanal f32le);
/// metin çerçevelerinde `{"type":"config","language":"tr","targets":["en"],
/// "names":"Kaja Kallas\nSayıştay = Court of Accounts"}`
/// ve `{"type":"stop"}`. Sunucu → istemci: [`LiveEvent`] (`partial` / `final`)
/// ve `{"type":"error"}`. Son cümlenin çevirisi gidince sunucu kapatır.
async fn live_session(state: Arc<AppState>, mut socket: WebSocket) -> anyhow::Result<()> {
    if state.room.active.swap(true, Ordering::AcqRel) {
        socket
            .send(error_message("başka bir canlı oturum sürüyor"))
            .await?;
        return Ok(socket.send(WsMessage::Close(None)).await?);
    }
    let seat = SpeakerSeat(state.clone());
    let session = LiveSession::new(
        state.engines.clone(),
        SessionConfig {
            targets: state.room.lock().targets(),
            ..SessionConfig::default()
        },
        Clock::real(),
    );
    let input = session.sender();
    {
        let mut inner = state.room.lock();
        inner.session = Some(input.clone());
        inner.recent.clear();
    }
    let _ = state
        .room
        .events
        .send(Arc::new(RoomEvent::Reset { kind: "reset" }));

    let (tx, mut events) = mpsc::unbounded_channel::<Result<LiveEvent, String>>();
    let worker_state = state.clone();
    let worker = std::thread::Builder::new()
        .name("cibs-oturum".into())
        .spawn(move || {
            let mut session = session;
            while !session.finished() {
                session.pump(Duration::from_millis(200));
                let events: Vec<LiveEvent> = session.take_events().collect();
                for e in events {
                    worker_state.room.publish(&e);
                    let _ = tx.send(Ok(e));
                }
                if let Some(e) = session.error.take() {
                    let _ = tx.send(Err(e.to_string()));
                }
            }
        })?;

    let mut open = true;
    loop {
        tokio::select! {
            event = events.recv() => match event {
                Some(Ok(e)) if open => open = socket.send(text(&e)).await.is_ok(),
                Some(Err(m)) if open => open = socket.send(error_message(&m)).await.is_ok(),
                Some(_) => {}
                None => break, // oturum bitti
            },
            msg = socket.recv(), if open => match msg {
                Some(Ok(WsMessage::Binary(b))) => {
                    let _ = input.send(Msg::Audio(audio::f32le(&b)));
                }
                Some(Ok(WsMessage::Text(t))) => {
                    if let Err(m) = control(&state, &input, &t) {
                        open = socket.send(error_message(&m)).await.is_ok();
                    }
                }
                Some(Ok(WsMessage::Close(_)) | Err(_)) | None => {
                    open = false;
                    let _ = input.send(Msg::Stop);
                }
                Some(Ok(_)) => {}
            },
        }
        if !open {
            let _ = input.send(Msg::Stop);
        }
    }
    let _ = worker.join();
    drop(seat);
    if open {
        close(socket).await;
    }
    Ok(())
}

/// Kapanış çerçevesini gönderir ve karşı tarafın yanıtını kısa süre bekler.
async fn close(mut socket: WebSocket) {
    let _ = socket.send(WsMessage::Close(None)).await;
    while let Ok(Some(Ok(_))) =
        tokio::time::timeout(Duration::from_millis(500), socket.recv()).await
    {}
}

fn control(state: &AppState, input: &Sender<Msg>, message: &str) -> Result<(), String> {
    #[derive(Deserialize)]
    #[serde(tag = "type", rename_all = "lowercase")]
    enum Control {
        Config {
            #[serde(default)]
            language: Option<String>,
            #[serde(default)]
            targets: Vec<String>,
            /// Toplantının ad ve terim listesi; verilmezse değişmez.
            #[serde(default)]
            names: Option<String>,
        },
        Stop,
    }
    match serde_json::from_str(message).map_err(|e| format!("anlaşılmayan ileti: {e}"))? {
        Control::Config {
            language,
            targets,
            names,
        } => {
            const MAX_NAMES: usize = 20_000;
            if names.as_ref().is_some_and(|n| n.len() > MAX_NAMES) {
                return Err("ad listesi çok uzun (en çok 20 bin harf)".into());
            }
            let parse = |l: &str| {
                language_code(l)
                    .map(str::to_string)
                    .map_err(|e| e.to_string())
            };
            let language = language
                .as_deref()
                .filter(|l| !l.is_empty())
                .map(parse)
                .transpose()?;
            let targets = targets.iter().map(|t| parse(t)).collect::<Result<_, _>>()?;
            let _ = input.send(Msg::Language(language));
            if let Some(names) = names {
                let _ = input.send(Msg::Names(names));
            }
            let mut inner = state.room.lock();
            inner.speaker_targets = targets;
            inner.update_session();
        }
        Control::Stop => {
            let _ = input.send(Msg::Stop);
        }
    }
    Ok(())
}

/// Dinleyici: `?lang=en` ile bağlanır, yalnız o dildeki çeviriyi alır.
async fn listen_ws(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<WsQuery>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    authorize(&headers, q.key.as_deref(), &state)?;
    check_origin(&headers, &state)?;
    let lang = code(q.lang.as_deref().unwrap_or("en"))?;
    Ok(ws.on_upgrade(move |socket| listen_session(state, socket, lang)))
}

fn for_listener(e: &LiveEvent, lang: &str) -> LiveEvent {
    let mut e = e.clone();
    e.tr.retain(|t, _| t == lang);
    e.check.retain(|t| t == lang);
    e.check_names.retain(|t| t == lang);
    e
}

async fn listen_session(state: Arc<AppState>, mut socket: WebSocket, lang: String) {
    /// Dinleyici ayrılınca dilini listeden düşürür.
    struct Seat(Arc<AppState>, String);
    impl Drop for Seat {
        fn drop(&mut self) {
            let mut inner = self.0.room.lock();
            if let Some(n) = inner.listeners.get_mut(&self.1) {
                *n -= 1;
                if *n == 0 {
                    inner.listeners.remove(&self.1);
                }
            }
            inner.update_session();
        }
    }
    let mut events = state.room.events.subscribe();
    let recent = {
        let mut inner = state.room.lock();
        *inner.listeners.entry(lang.clone()).or_default() += 1;
        inner.update_session();
        inner.recent.clone()
    };
    let _seat = Seat(state, lang.clone());
    for e in &recent {
        if socket.send(text(&for_listener(e, &lang))).await.is_err() {
            return;
        }
    }
    loop {
        tokio::select! {
            event = events.recv() => {
                let message = match event {
                    Ok(e) => match &*e {
                        RoomEvent::Live(e) => text(&for_listener(e, &lang)),
                        reset => text(reset),
                    },
                    // Yavaş bağlantı birkaç taslağı kaçırdı; sonrakiler gelir.
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => return,
                };
                if socket.send(message).await.is_err() {
                    return;
                }
            }
            msg = socket.recv() => {
                if matches!(msg, None | Some(Err(_)) | Some(Ok(WsMessage::Close(_)))) {
                    return;
                }
            }
        }
    }
}

// --- erişim denetimi --------------------------------------------------------------

/// `--api-key` verildiyse anahtarı ister. Tarayıcı WebSocket'e başlık
/// ekleyemediği için canlı uçlar anahtarı `?key=` ile de kabul eder.
fn authorize(
    headers: &HeaderMap,
    query_key: Option<&str>,
    state: &AppState,
) -> Result<(), ApiError> {
    let Some(expected) = state.api_key.as_deref() else {
        return Ok(());
    };
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(|v| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
                .unwrap_or(v)
        })
        .or(query_key);
    match given {
        Some(k) if same_secret(k, expected) => Ok(()),
        Some(_) => Err(ApiError::unauthorized("erişim anahtarı yanlış")),
        None => Err(ApiError::unauthorized("erişim anahtarı gerekli")),
    }
}

/// Süresi, kaç harfin tuttuğunu ele vermeyen karşılaştırma.
fn same_secret(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

/// Başka bir web sitesinin, kullanıcının tarayıcısı üzerinden yerel sunucuya
/// bağlanıp toplantıyı dinlemesini engeller. (WebSocket, tarayıcının köken
/// kuralına tabi değildir; denetimi sunucu yapmak zorundadır.)
fn check_origin(headers: &HeaderMap, state: &AppState) -> Result<(), ApiError> {
    let get = |name| {
        headers
            .get(name)
            .and_then(|v: &header::HeaderValue| v.to_str().ok())
    };
    let Some(origin) = get(header::ORIGIN) else {
        return Ok(()); // tarayıcı değil
    };
    let host = get(header::HOST).unwrap_or("");
    let origin_host = origin.split_once("://").map_or("", |(_, h)| h);
    let name = host.rsplit_once(':').map_or(host, |(n, _)| n);
    let local = matches!(name, "localhost" | "127.0.0.1" | "[::1]");
    if origin_host.eq_ignore_ascii_case(host) && (local || !state.loopback) {
        Ok(())
    } else {
        Err(ApiError {
            status: StatusCode::FORBIDDEN,
            message: "bu sayfadan bağlanılamaz".into(),
        })
    }
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn unauthorized(message: &str) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: message.into(),
        }
    }
}

impl From<qwen3_asr::Error> for ApiError {
    fn from(e: qwen3_asr::Error) -> Self {
        Self {
            status: match e {
                qwen3_asr::Error::Config(_) => StatusCode::BAD_REQUEST,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            },
            message: e.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.status.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };
        let body = serde_json::json!({ "error": { "message": self.message, "type": kind } });
        (self.status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qwen3_asr::engine::scripted::{EchoTranslator, ScriptedRecognizer};
    use qwen3_asr::live::lanes::{AsrLane, AsrRouter, MtLane};
    use qwen3_asr::live::policy::HypothesisKind;
    use qwen3_asr::live::text::Word;
    use qwen3_asr::live::vad::EnergyVad;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Sahte motorlarla gerçek bir porta bağlanan sunucu.
    async fn serve(api_key: Option<&str>) -> SocketAddr {
        let recognizer = ScriptedRecognizer {
            words: vec![Word::new("Merhaba.", 0.0, 0.5)],
            kind: HypothesisKind::Window,
            stream_starts: vec![],
        };
        let mt = MtLane::spawn(|| Ok(Box::new(EchoTranslator::default()))).unwrap();
        let state = Arc::new(AppState {
            engines: Engines {
                asr: AsrRouter::single(AsrLane::spawn(Box::new(recognizer))),
                mt: Some(mt),
                draft_mt: None,
                second: None,
                vad: Arc::new(|| Box::new(EnergyVad::default())),
                glossary: Arc::default(),
            },
            room: Room::default(),
            api_key: api_key.map(str::to_string),
            model_id: "cibs".into(),
            loopback: true,
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app(state, 8)).await.unwrap() });
        addr
    }

    /// Ham HTTP isteği gönderir; durum kodunu ve yanıtı döndürür.
    async fn send(addr: SocketAddr, request: Vec<u8>) -> (u16, String) {
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        // Sunucu büyük gövdeyi okumadan reddederse yazma yarıda kalabilir.
        let _ = s.write_all(&request).await;
        let mut out = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(5), async {
            let mut buf = [0u8; 4096];
            while let Ok(n) = s.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..n]);
                if out.starts_with(b"HTTP/1.1 101") {
                    break;
                }
            }
        })
        .await;
        let text = String::from_utf8_lossy(&out).into_owned();
        let status = text.split(' ').nth(1).and_then(|s| s.parse().ok());
        (status.unwrap_or(0), text)
    }

    fn upload(addr: SocketAddr, seconds: usize, format: &str) -> Vec<u8> {
        let mut wav = std::io::Cursor::new(Vec::new());
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::new(&mut wav, spec).unwrap();
        for i in 0..seconds * 16000 {
            // Zaman damgası gibi okunan ilk örnek sıfır, gerisi duyulur ses.
            w.write_sample(if i == 0 { 0i16 } else { 3000 }).unwrap();
        }
        w.finalize().unwrap();
        let mut body = format!(
            "--X\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\ntr\r\n\
             --X\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{format}\r\n\
             --X\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n"
        )
        .into_bytes();
        body.extend(wav.into_inner());
        body.extend(b"\r\n--X--\r\n");
        let mut req = format!(
            "POST /v1/audio/transcriptions HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\
             Content-Type: multipart/form-data; boundary=X\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .into_bytes();
        req.extend(body);
        req
    }

    fn websocket(addr: SocketAddr, path: &str, origin: &str) -> Vec<u8> {
        format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nOrigin: {origin}\r\nUpgrade: websocket\r\n\
             Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
        )
        .into_bytes()
    }

    #[tokio::test]
    async fn subtitle_formats_are_honoured() {
        let addr = serve(None).await;
        let (status, body) = send(addr, upload(addr, 1, "srt")).await;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("1\n00:00:00,000 --> "), "{body}");
        let (_, body) = send(addr, upload(addr, 1, "vtt")).await;
        assert!(body.contains("WEBVTT\n\n00:00:00.000 --> "), "{body}");
        let (status, _) = send(addr, upload(addr, 1, "pdf")).await;
        assert_eq!(status, 400);
    }

    #[tokio::test]
    async fn uploads_over_two_megabytes_are_accepted() {
        let addr = serve(None).await;
        // 100 sn = 3,2 MB: axum'un öntanımlı sınırının üstü.
        let (status, body) = send(addr, upload(addr, 100, "json")).await;
        assert_eq!(status, 200, "{body}");
        // Sunucunun kendi sınırı (burada 8 MB) yine geçerli.
        let (status, _) = send(addr, upload(addr, 300, "json")).await;
        assert_eq!(status, 413);
    }

    #[tokio::test]
    async fn live_endpoints_require_the_key() {
        let addr = serve(Some("gizli")).await;
        let own = format!("http://{addr}");
        for path in ["/v1/live", "/v1/listen?lang=en", "/v1/live?key=yanlis"] {
            let (status, _) = send(addr, websocket(addr, path, &own)).await;
            assert_eq!(status, 401, "{path}");
        }
        for path in ["/v1/live?key=gizli", "/v1/listen?lang=en&key=gizli"] {
            let (status, _) = send(addr, websocket(addr, path, &own)).await;
            assert_eq!(status, 101, "{path}");
        }
    }

    #[tokio::test]
    async fn other_web_sites_cannot_listen_in() {
        let addr = serve(None).await;
        let (status, _) = send(
            addr,
            websocket(addr, "/v1/listen?lang=en", "http://kotu.example"),
        )
        .await;
        assert_eq!(status, 403);
        let own = format!("http://{addr}");
        let (status, _) = send(addr, websocket(addr, "/v1/listen?lang=en", &own)).await;
        assert_eq!(status, 101);
    }
}
