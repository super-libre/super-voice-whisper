// SPDX-License-Identifier: GPL-3.0-only
//! Whisper subprocess backend: serves the Super Voice `/v1` contract over a
//! pathname Unix socket (`SUPER_VOICE_BACKEND_SOCKET`), loading the model from
//! `SUPER_VOICE_BACKEND_DIR/models/<name>`. A Super STT daemon sets those as
//! `SUPER_STT_BACKEND_*`, which are read when the others are not set.
//! Self-contained — no Super Voice deps.
//!
//! On Windows, `SUPER_VOICE_BACKEND_SOCKET` names a pipe (`\\.\pipe\...`)
//! instead, which the daemon creates and hands down. See `serve`.

#![allow(clippy::doc_markdown)]

use std::convert::Infallible;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(unix)]
use tokio::net::UnixListener;
use tokio::sync::mpsc;

mod context;
mod inference;
mod progress;
mod whisper;
mod words;

use inference::{Transcript, WhisperEngine};
use progress::Report;

/// This backend implements exactly one provider (the model routing class every
/// one of its models declares). A `/v1/load` naming any other provider is
/// `400 invalid_model` per docs/protocol/backend/contract.md.
const PROVIDER: &str = "local_whisper";

/// Names the Unix socket to bind, or on Windows the pipe to serve.
const ENV_SOCKET: &str = "SUPER_VOICE_BACKEND_SOCKET";
/// Names the backend's own directory, which holds the downloaded weights.
const ENV_DIR: &str = "SUPER_VOICE_BACKEND_DIR";
/// Names the one directory the backend may write to: where CubeCL keeps the
/// GPU kernels it compiled and the loader the 4-bit blocks it made, so that
/// only a first load pays for them.
const ENV_CACHE_DIR: &str = "SUPER_VOICE_BACKEND_CACHE_DIR";
/// Windows only: the handle of the pipe instance the daemon hands down.
#[cfg(windows)]
const ENV_PIPE_HANDLE: &str = "SUPER_VOICE_BACKEND_PIPE_HANDLE";

/// One of the `ENV_*` variables, or its Super STT spelling when it is not set.
///
/// A Super Voice daemon sets both spellings. A Super STT daemon sets only
/// `SUPER_STT_BACKEND_*`, and its releases are still installed.
fn backend_var(name: &str) -> Option<OsString> {
    std::env::var_os(name).or_else(|| {
        let rest = name.strip_prefix("SUPER_VOICE_")?;
        std::env::var_os(format!("SUPER_STT_{rest}"))
    })
}

#[derive(Clone, Copy)]
enum LoadState {
    Starting,
    Loading,
    Ready,
    Error,
}

impl LoadState {
    fn as_str(self) -> &'static str {
        match self {
            LoadState::Starting => "starting",
            LoadState::Loading => "loading",
            LoadState::Ready => "ready",
            LoadState::Error => "error",
        }
    }
}

struct Status {
    state: LoadState,
    model: Option<String>,
    device: Option<String>,
    reason: Option<String>,
    /// How far a load has got, sent only while `state` is `loading`.
    report: Report,
}

impl Default for Status {
    fn default() -> Self {
        Self {
            state: LoadState::Starting,
            model: None,
            device: None,
            reason: None,
            report: Report::default(),
        }
    }
}

struct AppState {
    backend_dir: PathBuf,
    status: Mutex<Status>,
    engine: Mutex<Option<WhisperEngine>>,
}

fn main() -> anyhow::Result<()> {
    // CUDA's NVRTC compiles little more than one kernel at a time per process,
    // so on Linux a first load's kernels compile in worker processes: this same
    // executable, started again. In a worker this call serves and never
    // returns, so it comes before anything else runs, writes or spawns. In
    // builds for other accelerators it does nothing.
    cubecl::init_compiler_workers();

    // CubeCL keeps the machine code of every kernel in its own cache, so the
    // NVIDIA driver's copy is never read back (`docs/cuda-driver-cache.md`).
    // A value the environment already sets wins.
    if cfg!(feature = "cuda") && std::env::var_os("CUDA_CACHE_DISABLE").is_none() {
        // Safety: no other thread exists yet; the runtime starts in `run`.
        unsafe { std::env::set_var("CUDA_CACHE_DISABLE", "1") };
    }
    run()
}

/// The backend itself, on Tokio's runtime.
#[tokio::main]
async fn run() -> anyhow::Result<()> {
    // Asked by `just stage`, for the `build.json` it writes beside the binary.
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--built-for")
    {
        for accel in inference::built_for() {
            println!("{accel}");
        }
        return Ok(());
    }

    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        // CubeCL's ROCm compiler logs its whole IR after every pass at `info`.
        .filter_module("pliron", log::LevelFilter::Warn)
        .init();

    let cache_dir = backend_var(ENV_CACHE_DIR).map(PathBuf::from);
    if cache_dir.is_none() {
        log::warn!(
            "{ENV_CACHE_DIR} is not set, so compiled GPU kernels and 4-bit blocks are not kept \
             between runs"
        );
    }
    inference::configure_cubecl(cache_dir.as_deref());

    let socket =
        PathBuf::from(backend_var(ENV_SOCKET).context("SUPER_VOICE_BACKEND_SOCKET must be set")?);
    let backend_dir = backend_var(ENV_DIR).context("SUPER_VOICE_BACKEND_DIR must be set")?;

    let state = Arc::new(AppState {
        backend_dir: PathBuf::from(backend_dir),
        status: Mutex::new(Status::default()),
        engine: Mutex::new(None),
    });

    let app = router(state);

    serve(&socket, app).await
}

/// Serve `app` on the pathname Unix socket `socket`, one task per connection.
#[cfg(unix)]
async fn serve(socket: &Path, app: Router) -> anyhow::Result<()> {
    if let Some(parent) = socket.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let _ = std::fs::remove_file(socket);
    let listener =
        UnixListener::bind(socket).with_context(|| format!("bind {}", socket.display()))?;
    log::info!("whisper backend serving /v1 on {}", socket.display());

    loop {
        let (stream, _) = listener.accept().await?;
        spawn_connection(stream, app.clone());
    }
}

/// Serve `app` on the named pipe `pipe`, one task per connection.
///
/// The backend runs in an AppContainer, where it can make no pipe of its own.
/// The daemon creates the pipe, with an ACL for the user, `SYSTEM` and the
/// container, and hands its first instance down: the instance's handle is in
/// `SUPER_VOICE_BACKEND_PIPE_HANDLE`. This serves that instance, and makes
/// the next one each time a client connects, so one instance always waits for
/// the next client, as a listener's backlog would. The next instances join
/// the daemon's pipe and keep its ACL. A backend that asked to be the first
/// instance would be refused.
#[cfg(windows)]
async fn serve(pipe: &Path, app: Router) -> anyhow::Result<()> {
    use std::os::windows::io::RawHandle;
    use tokio::net::windows::named_pipe::NamedPipeServer;

    let handle = backend_var(ENV_PIPE_HANDLE).context(
        "SUPER_VOICE_BACKEND_PIPE_HANDLE must be set: on Windows the daemon creates \
         the backend's pipe and hands it down",
    )?;
    let handle: usize = handle
        .to_str()
        .and_then(|h| h.parse().ok())
        .with_context(|| {
            format!(
                "SUPER_VOICE_BACKEND_PIPE_HANDLE is not a handle: {}",
                handle.to_string_lossy()
            )
        })?;
    // SAFETY: the daemon handed this handle down for this process to serve,
    // and nothing else here owns it.
    let mut next = unsafe { NamedPipeServer::from_raw_handle(handle as RawHandle) }
        .with_context(|| format!("serve the pipe {} the daemon handed down", pipe.display()))?;
    log::info!("whisper backend serving /v1 on {}", pipe.display());

    loop {
        if let Err(e) = next.connect().await {
            // A client that left before it was let in leaves the instance
            // unusable. The next one is made before this one closes, so the
            // pipe is never without one.
            log::warn!("a client could not connect to {}: {e}", pipe.display());
            next = next_pipe_instance(pipe)?;
            continue;
        }
        let client = std::mem::replace(&mut next, next_pipe_instance(pipe)?);
        spawn_connection(client, app.clone());
    }
}

/// Make another instance of the daemon's pipe `pipe`, for the next client.
/// Only this machine's clients may connect.
#[cfg(windows)]
fn next_pipe_instance(
    pipe: &Path,
) -> anyhow::Result<tokio::net::windows::named_pipe::NamedPipeServer> {
    tokio::net::windows::named_pipe::ServerOptions::new()
        .reject_remote_clients(true)
        .create(pipe)
        .with_context(|| format!("make another instance of the pipe {}", pipe.display()))
}

/// Serve one connection's HTTP/1.1 requests with `app`.
fn spawn_connection<S>(stream: S, app: Router)
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let io = TokioIo::new(stream);
        let svc = TowerToHyperService::new(app);
        if let Err(e) = hyper::server::conn::http1::Builder::new()
            .serve_connection(io, svc)
            .await
        {
            log::debug!("connection ended: {e}");
        }
    });
}

/// Build the `/v1` router. Extracted from `main` so handlers can be exercised
/// in-process by the tests below without spawning the binary.
fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/ping", get(ping))
        .route("/v1/status", get(get_status))
        .route("/v1/load", post(load))
        .route("/v1/transcribe", post(transcribe))
        .route("/v1/cancel", post(cancel))
        // Audio payloads (f32 arrays as JSON) easily exceed the 2 MB default.
        .layer(DefaultBodyLimit::disable())
        .with_state(state)
}

async fn ping() -> Json<Value> {
    Json(json!({ "status": "success", "message": "pong" }))
}

async fn get_status(State(s): State<Arc<AppState>>) -> Json<Value> {
    let st = s.status.lock().unwrap();
    let mut out = json!({ "status": "success", "state": st.state.as_str() });
    if let Some(m) = &st.model {
        // The contract's model identity is (name, provider); this backend's
        // provider is fixed, so report it alongside the name.
        out["model"] = json!({ "name": m, "provider": PROVIDER });
    }
    if let Some(d) = &st.device {
        out["device"] = json!(d);
    }
    if let Some(r) = &st.reason {
        out["reason"] = json!(r);
    }
    if matches!(st.state, LoadState::Loading) {
        add_report(&mut out, st.report);
    }
    Json(out)
}

/// A load's `phase`, `step` and `progress`, each only once it has said: an
/// absent `progress` reads as indeterminate.
fn add_report(body: &mut Value, report: Report) {
    if let Some(phase) = report.phase {
        body["phase"] = json!(phase.as_str());
    }
    if let Some(step) = report.step {
        body["step"] = json!(step.as_str());
    }
    if let Some(progress) = report.progress {
        body["progress"] = json!(progress);
    }
}

#[derive(Deserialize)]
struct LoadReq {
    name: String,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    device: Option<String>,
}

async fn load(State(s): State<Arc<AppState>>, Json(req): Json<LoadReq>) -> impl IntoResponse {
    // Contract: an unimplemented (name, provider) is a client error. This
    // backend serves only PROVIDER, so a mismatched provider is `invalid_model`.
    if let Some(provider) = &req.provider
        && provider != PROVIDER
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "status": "error", "message": "invalid_model" })),
        );
    }
    {
        let mut st = s.status.lock().unwrap();
        // Contract: reject a concurrent load. A model switch is a fresh load
        // after the daemon tears this backend down, so only an in-flight load on
        // this instance trips `already_loading`.
        if matches!(st.state, LoadState::Loading) {
            return (
                StatusCode::CONFLICT,
                Json(json!({ "status": "error", "message": "already_loading" })),
            );
        }
        st.state = LoadState::Loading;
        st.model = Some(req.name.clone());
        st.device = None;
        st.reason = None;
        st.report = Report::default();
    }
    let dir = s.backend_dir.join("models").join(&req.name);
    let force_cpu = req.device.as_deref() == Some("cpu");
    let model_name = req.name.clone();
    let s2 = Arc::clone(&s);
    tokio::spawn(async move {
        let reporter = Arc::clone(&s2);
        let res = tokio::task::spawn_blocking(move || {
            // A report that arrives once the load has ended changes nothing.
            let report = move |report: Report| {
                let mut st = reporter.status.lock().unwrap();
                if matches!(st.state, LoadState::Loading) {
                    st.report = report;
                }
            };
            WhisperEngine::load_reporting(&dir, &model_name, force_cpu, &report)
        })
        .await;
        match res {
            Ok(Ok(engine)) => {
                let label = engine.device_label().to_string();
                *s2.engine.lock().unwrap() = Some(engine);
                let mut st = s2.status.lock().unwrap();
                st.device = Some(label);
                st.state = LoadState::Ready;
                log::info!("model loaded; ready");
            }
            Ok(Err(e)) => {
                let mut st = s2.status.lock().unwrap();
                st.state = LoadState::Error;
                st.reason = Some(format!("{e:#}"));
                log::error!("model load failed: {e:#}");
            }
            Err(e) => {
                let mut st = s2.status.lock().unwrap();
                st.state = LoadState::Error;
                st.reason = Some(format!("load task panicked: {e}"));
            }
        }
    });
    (
        StatusCode::ACCEPTED,
        Json(json!({ "status": "success", "message": "Loading started" })),
    )
}

#[derive(Deserialize, Default)]
struct TranscribeOptions {
    #[serde(default)]
    stream_realtime: bool,
    /// Whether to send `words`: only `true` asks (see
    /// [`inference::words_wanted`]). Read as any JSON value, so that a value
    /// this backend does not know asks for nothing rather than failing the
    /// request.
    #[serde(default)]
    words: Option<Value>,
}

#[derive(Deserialize)]
struct TranscribeReq {
    audio_data: Vec<f32>,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    options: TranscribeOptions,
}

async fn transcribe(
    State(s): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<TranscribeReq>,
) -> Response {
    if !matches!(s.status.lock().unwrap().state, LoadState::Ready) {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "status": "error", "message": "not_ready" })),
        )
            .into_response();
    }
    // Contract: empty `audio_data` is a client error, not an inference failure
    // (docs/protocol/backend/contract.md → 400 invalid_audio). Guarding here also
    // keeps an empty buffer out of mel extraction (0 frames → empty transcription).
    if req.audio_data.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "status": "error", "message": "invalid_audio" })),
        )
            .into_response();
    }
    let sample_rate = req.sample_rate.unwrap_or(16000);
    let audio = req.audio_data;
    let language = req.language;
    // The daemon's, not the caller's: read from the headers, not the body.
    let context = context::from_headers(&headers);

    let words = inference::words_wanted(req.options.words.as_ref());

    if req.options.stream_realtime {
        transcribe_streaming(s, audio, sample_rate, language, context, words)
    } else {
        transcribe_oneshot(s, audio, sample_rate, language, context, words).await
    }
}

async fn transcribe_oneshot(
    s: Arc<AppState>,
    audio: Vec<f32>,
    sample_rate: u32,
    language: Option<String>,
    context: String,
    words: bool,
) -> Response {
    let s2 = Arc::clone(&s);
    let result = tokio::task::spawn_blocking(move || {
        let mut guard = s2.engine.lock().unwrap();
        let engine = guard
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("engine not loaded"))?;
        // Released whether or not the transcription failed: a failed
        // request's memory is just as dead.
        let transcript =
            engine.transcribe(&audio, sample_rate, language.as_deref(), &context, words);
        engine.release_memory();
        transcript
    })
    .await;
    match result {
        Ok(Ok(transcript)) => {
            let mut body = transcript_json(&transcript);
            body["status"] = json!("success");
            (StatusCode::OK, Json(body)).into_response()
        }
        Ok(Err(e)) => {
            let msg = format!("{e:#}");
            let code = if msg.contains("unsupported_language") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            let body = if msg.contains("unsupported_language") {
                json!({ "status": "error", "message": "unsupported_language" })
            } else {
                json!({ "status": "error", "message": "inference_failed", "detail": msg })
            };
            (code, Json(body)).into_response()
        }
        // A task panic is still an inference failure; the contract documents
        // `inference_failed` for 500, so report that (the panic is in `detail`).
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(
                json!({ "status": "error", "message": "inference_failed", "detail": format!("panicked: {e}") }),
            ),
        )
            .into_response(),
    }
}

// Owned `s` mirrors `transcribe_oneshot`'s signature for symmetry; clippy
// nags because the body only borrows it.
#[allow(clippy::needless_pass_by_value)]
fn transcribe_streaming(
    s: Arc<AppState>,
    audio: Vec<f32>,
    sample_rate: u32,
    language: Option<String>,
    context: String,
    words: bool,
) -> Response {
    let (tx, mut rx) = mpsc::unbounded_channel::<SseFrame>();
    let s2 = Arc::clone(&s);
    let preview_tx = tx.clone();

    tokio::task::spawn_blocking(move || {
        let mut guard = s2.engine.lock().unwrap();
        let Some(engine) = guard.as_mut() else {
            let _ = tx.send(SseFrame::Error("engine not loaded".to_string()));
            return;
        };
        let result = engine.transcribe_streaming(
            &audio,
            sample_rate,
            language.as_deref(),
            &context,
            words,
            |t| {
                let _ = preview_tx.send(SseFrame::Preview(t.to_string()));
            },
        );
        match result {
            Ok(transcript) => {
                let _ = tx.send(SseFrame::Done(transcript));
            }
            Err(e) => {
                let _ = tx.send(SseFrame::Error(format!("{e:#}")));
            }
        }
        // After the last frame, which the caller has no reason to wait on;
        // the lock is held until it is done.
        engine.release_memory();
    });

    let stream = async_stream::stream! {
        while let Some(frame) = rx.recv().await {
            let terminal = frame.is_terminal();
            yield Ok::<_, Infallible>(frame.encode());
            if terminal {
                break;
            }
        }
    };

    let body = Body::from_stream(stream);
    let mut resp = Response::new(body);
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    resp
}

enum SseFrame {
    Preview(String),
    Done(Transcript),
    Error(String),
}

/// A transcript as the contract sends it: `transcription`, and `words` when
/// there are words.
fn transcript_json(transcript: &Transcript) -> Value {
    let mut body = json!({ "transcription": transcript.text });
    if let Some(words) = &transcript.words {
        body["words"] = json!(words);
    }
    body
}

impl SseFrame {
    fn encode(&self) -> bytes::Bytes {
        let s = match self {
            Self::Preview(t) => format!(
                "event: preview\ndata: {}\n\n",
                serde_json::to_string(&json!({ "text": t })).unwrap()
            ),
            Self::Done(t) => format!(
                "event: done\ndata: {}\n\n",
                serde_json::to_string(&transcript_json(t)).unwrap()
            ),
            Self::Error(m) => format!(
                "event: error\ndata: {}\n\n",
                serde_json::to_string(&json!({ "message": m })).unwrap()
            ),
        };
        bytes::Bytes::from(s)
    }

    fn is_terminal(&self) -> bool {
        matches!(self, Self::Done(_) | Self::Error(_))
    }
}

async fn cancel() -> Json<Value> {
    Json(json!({ "status": "success", "message": "Cancelled" }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt; // for `oneshot`

    fn test_state() -> Arc<AppState> {
        Arc::new(AppState {
            backend_dir: std::env::temp_dir(),
            status: Mutex::new(Status::default()),
            engine: Mutex::new(None),
        })
    }

    async fn json_body(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn ping_returns_pong() {
        let resp = router(test_state())
            .oneshot(Request::get("/v1/ping").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(json_body(resp).await["message"], "pong");
    }

    #[tokio::test]
    async fn status_is_starting_before_load() {
        let resp = router(test_state())
            .oneshot(Request::get("/v1/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(json_body(resp).await["state"], "starting");
    }

    #[tokio::test]
    async fn cancel_acks() {
        let resp = router(test_state())
            .oneshot(Request::post("/v1/cancel").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(json_body(resp).await["message"], "Cancelled");
    }

    #[tokio::test]
    async fn transcribe_before_ready_conflicts() {
        let body =
            serde_json::to_vec(&json!({ "audio_data": [0.0f32, 0.1], "sample_rate": 16000 }))
                .unwrap();
        let resp = router(test_state())
            .oneshot(
                Request::post("/v1/transcribe")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        assert_eq!(json_body(resp).await["message"], "not_ready");
    }

    #[tokio::test]
    async fn transcribe_empty_audio_is_invalid() {
        // Ready state, but empty audio_data → 400 invalid_audio (contract), before
        // the engine is ever touched (so no model needed to exercise it).
        let state = test_state();
        state.status.lock().unwrap().state = LoadState::Ready;
        let body = serde_json::to_vec(&json!({ "audio_data": [], "sample_rate": 16000 })).unwrap();
        let resp = router(state)
            .oneshot(
                Request::post("/v1/transcribe")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(json_body(resp).await["message"], "invalid_audio");
    }

    #[test]
    fn load_state_wire_strings() {
        assert_eq!(LoadState::Starting.as_str(), "starting");
        assert_eq!(LoadState::Loading.as_str(), "loading");
        assert_eq!(LoadState::Ready.as_str(), "ready");
        assert_eq!(LoadState::Error.as_str(), "error");
    }

    #[tokio::test]
    async fn status_reports_progress_only_while_loading() {
        use crate::progress::{Phase, Step};

        let state = test_state();
        let status = || async {
            let resp = router(Arc::clone(&state))
                .oneshot(Request::get("/v1/status").body(Body::empty()).unwrap())
                .await
                .unwrap();
            json_body(resp).await
        };
        let set = |load: LoadState, report: Report| {
            let mut st = state.status.lock().unwrap();
            st.state = load;
            st.model = Some("whisper-tiny".to_string());
            st.report = report;
        };

        // Before the load has said anything.
        set(LoadState::Loading, Report::default());
        let v = status().await;
        assert_eq!(v["state"], "loading");
        for field in ["phase", "step", "progress"] {
            assert!(v.get(field).is_none(), "{field} before the load said: {v}");
        }

        // A first load: the weights, then the kernels built.
        for (step, wire) in [
            (Step::LoadingWeights, "loading_weights"),
            (Step::BuildingKernels, "building_kernels"),
        ] {
            set(
                LoadState::Loading,
                Report {
                    phase: Some(Phase::InitialSetup),
                    step: Some(step),
                    progress: Some(0.5),
                },
            );
            let v = status().await;
            assert_eq!(v["phase"], "initial_setup");
            assert_eq!(v["step"], wire);
            assert_eq!(v["progress"], 0.5);
            assert_eq!(v["model"]["name"], "whisper-tiny");
        }

        // A later load: the weights, then a warm-up that finds them built.
        for (step, wire) in [
            (Step::LoadingWeights, "loading_weights"),
            (Step::WarmingUp, "warming_up"),
        ] {
            set(
                LoadState::Loading,
                Report {
                    phase: Some(Phase::Loading),
                    step: Some(step),
                    progress: Some(0.25),
                },
            );
            let v = status().await;
            assert_eq!(v["phase"], "loading");
            assert_eq!(v["step"], wire);
            assert_eq!(v["progress"], 0.25);
        }

        // Nothing once the load has ended, however it ended.
        let late = Report {
            phase: Some(Phase::InitialSetup),
            step: Some(Step::BuildingKernels),
            progress: Some(0.9),
        };
        for (load, wire) in [(LoadState::Ready, "ready"), (LoadState::Error, "error")] {
            set(load, late);
            let v = status().await;
            assert_eq!(v["state"], wire);
            for field in ["phase", "step", "progress"] {
                assert!(v.get(field).is_none(), "{field} once {wire}: {v}");
            }
        }
    }

    #[tokio::test]
    async fn status_includes_populated_fields() {
        let state = test_state();
        {
            let mut st = state.status.lock().unwrap();
            st.state = LoadState::Ready;
            st.model = Some("whisper-tiny".to_string());
            st.device = Some("cuda".to_string());
            st.reason = Some("recovered".to_string());
        }
        let resp = router(state)
            .oneshot(Request::get("/v1/status").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let v = json_body(resp).await;
        assert_eq!(v["state"], "ready");
        assert_eq!(v["model"]["name"], "whisper-tiny");
        assert_eq!(v["model"]["provider"], "local_whisper");
        assert_eq!(v["device"], "cuda");
        assert_eq!(v["reason"], "recovered");
    }

    #[tokio::test]
    async fn load_rejects_mismatched_provider() {
        let body =
            serde_json::to_vec(&json!({ "name": "whisper-tiny", "provider": "openai" })).unwrap();
        let resp = router(test_state())
            .oneshot(
                Request::post("/v1/load")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(json_body(resp).await["message"], "invalid_model");
    }

    #[tokio::test]
    async fn load_rejects_concurrent_load() {
        let state = test_state();
        state.status.lock().unwrap().state = LoadState::Loading;
        let body = serde_json::to_vec(&json!({ "name": "whisper-tiny" })).unwrap();
        let resp = router(state)
            .oneshot(
                Request::post("/v1/load")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
        assert_eq!(json_body(resp).await["message"], "already_loading");
    }

    #[tokio::test]
    async fn load_sets_model_name_synchronously() {
        // The handler sets the model name before spawning the load task, and the
        // error path leaves it intact — so it's readable right after the 202.
        let state = test_state();
        let body = serde_json::to_vec(&json!({ "name": "whisper-tiny", "device": "cpu" })).unwrap();
        let resp = router(Arc::clone(&state))
            .oneshot(
                Request::post("/v1/load")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED);
        assert_eq!(
            state.status.lock().unwrap().model.as_deref(),
            Some("whisper-tiny")
        );
    }

    #[tokio::test]
    async fn load_missing_weights_transitions_to_error() {
        // backend_dir is a temp dir with no models/, so the load fails fast.
        let state = test_state();
        let body = serde_json::to_vec(&json!({ "name": "whisper-tiny", "device": "cpu" })).unwrap();
        let resp = router(Arc::clone(&state))
            .oneshot(
                Request::post("/v1/load")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::ACCEPTED);

        // The load runs in a spawned task; with no weights it must reach `error`.
        for _ in 0..250 {
            if matches!(state.status.lock().unwrap().state, LoadState::Error) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("load did not reach error state");
    }

    /// The daemon asks with `options.words: true`. A value this backend does
    /// not know parses too, and asks for nothing, rather than failing the
    /// request.
    #[test]
    fn a_request_asking_for_words_parses() {
        for (words, asks) in [
            (json!(true), true),
            (json!("raw"), false),
            (json!(false), false),
            (json!("scores"), false),
            (json!(7), false),
            (json!({ "kind": "raw" }), false),
        ] {
            let req: TranscribeReq = serde_json::from_value(
                json!({ "audio_data": [0.0], "options": { "words": words } }),
            )
            .unwrap_or_else(|e| panic!("{words}: {e}"));
            assert_eq!(
                inference::words_wanted(req.options.words.as_ref()),
                asks,
                "{words}"
            );
        }
        let req: TranscribeReq = serde_json::from_value(json!({ "audio_data": [0.0] })).unwrap();
        assert!(!inference::words_wanted(req.options.words.as_ref()));
    }

    /// The body carries `words` beside `transcription` and nothing else of
    /// theirs: no scorer, no times. Without words it is the plain transcript.
    #[test]
    fn the_transcript_body_has_the_contracts_shape() {
        let plain = Transcript {
            text: "Ship it.".to_string(),
            words: None,
        };
        assert_eq!(
            transcript_json(&plain),
            json!({ "transcription": "Ship it." })
        );
        let with = Transcript {
            text: "Ship it.".to_string(),
            words: Some(vec![
                words::Word {
                    text: "Ship".to_string(),
                    confidence: 0.5,
                    alternatives: vec!["Shop".to_string()],
                },
                words::Word {
                    text: "it.".to_string(),
                    confidence: 1.0,
                    alternatives: Vec::new(),
                },
            ]),
        };
        assert_eq!(
            transcript_json(&with),
            json!({
                "transcription": "Ship it.",
                "words": [
                    { "text": "Ship", "confidence": 0.5, "alternatives": ["Shop"] },
                    { "text": "it.", "confidence": 1.0 },
                ],
            })
        );
    }

    #[test]
    fn sse_frame_encoding_and_terminality() {
        // Preview frames are non-terminal; done/error frames end the stream.
        let preview = SseFrame::Preview("hi".to_string());
        assert!(!preview.is_terminal());
        let s = String::from_utf8(preview.encode().to_vec()).unwrap();
        assert!(s.starts_with("event: preview\n"), "{s:?}");
        assert!(s.contains(r#""text":"hi""#), "{s:?}");
        assert!(s.ends_with("\n\n"), "{s:?}");

        let done = SseFrame::Done(Transcript {
            text: "final text".to_string(),
            words: None,
        });
        assert!(done.is_terminal());
        let s = String::from_utf8(done.encode().to_vec()).unwrap();
        assert!(s.starts_with("event: done\n"), "{s:?}");
        assert!(s.contains(r#""transcription":"final text""#), "{s:?}");

        let err = SseFrame::Error("boom".to_string());
        assert!(err.is_terminal());
        let s = String::from_utf8(err.encode().to_vec()).unwrap();
        assert!(s.starts_with("event: error\n"), "{s:?}");
        assert!(s.contains(r#""message":"boom""#), "{s:?}");
    }
}
