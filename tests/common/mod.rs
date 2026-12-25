// SPDX-License-Identifier: GPL-3.0-only
//! Minimal "mock daemon": spawns the real backend binary and drives the `/v1`
//! contract over the Unix socket the same way the daemon does. Self-contained —
//! no Super Voice dependency.
//!
//! On Windows it serves a named pipe instead, set up as the daemon sets it up:
//! this creates the pipe's first instance and hands it down to the backend.

#![allow(dead_code)] // each test file uses a subset

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper_util::rt::TokioIo;
use serde_json::Value;
#[cfg(unix)]
use tokio::net::UnixStream;

static SOCKET_COUNTER: AtomicU64 = AtomicU64::new(0);

pub struct Backend {
    child: Child,
    socket: PathBuf,
}

impl Backend {
    /// Spawn the backend binary against `backend_dir`, as a Super Voice daemon
    /// does; wait until `/v1/ping` answers.
    pub async fn spawn(backend_dir: &Path) -> Backend {
        Self::spawn_with_prefix(backend_dir, "SUPER_VOICE").await
    }

    /// Like [`Self::spawn`], with the variables a Super STT daemon sets, which
    /// are spelled `SUPER_STT_BACKEND_*` and nothing else.
    pub async fn spawn_as_super_stt(backend_dir: &Path) -> Backend {
        Self::spawn_with_prefix(backend_dir, "SUPER_STT").await
    }

    async fn spawn_with_prefix(backend_dir: &Path, prefix: &str) -> Backend {
        let idx = SOCKET_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("whisper-test-{}-{idx}.sock", std::process::id());
        let mut command = Command::new(env!("CARGO_BIN_EXE_super-voice-backend-whisper"));
        command
            .env(format!("{prefix}_BACKEND_DIR"), backend_dir)
            .env("RUST_LOG", "warn");
        let (child, socket) = spawn_serving(&mut command, prefix, &name);
        let backend = Backend { child, socket };
        // Generous headroom: the freshly-built binary may start slowly on a cold
        // CI runner. A timeout here panics with a clear "did not start" message.
        backend.wait_for_ping(Duration::from_secs(20)).await;
        backend
    }

    async fn wait_for_ping(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok((200, _)) = self.request("GET", "/v1/ping", Vec::new()).await {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "backend did not start in {timeout:?}"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// One HTTP request over the Unix socket, or on Windows the pipe.
    /// Returns `(status, body_bytes)`.
    pub async fn request(
        &self,
        method: &str,
        path: &str,
        body: Vec<u8>,
    ) -> std::io::Result<(u16, Vec<u8>)> {
        self.request_with_headers(method, path, body, &[]).await
    }

    /// Like [`Self::request`], with `headers` added to the request.
    pub async fn request_with_headers(
        &self,
        method: &str,
        path: &str,
        body: Vec<u8>,
        headers: &[(&str, String)],
    ) -> std::io::Result<(u16, Vec<u8>)> {
        let io = TokioIo::new(connect(&self.socket).await?);
        let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .map_err(std::io::Error::other)?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut req = hyper::Request::builder()
            .method(method)
            .uri(path)
            .header("host", "backend.local")
            .header("content-type", "application/json")
            .header("x-stt-model", "whisper-tiny");
        for (name, value) in headers {
            req = req.header(*name, value);
        }
        let req = req.body(Full::new(Bytes::from(body))).unwrap();
        let resp = sender
            .send_request(req)
            .await
            .map_err(std::io::Error::other)?;
        let status = resp.status().as_u16();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .map_err(std::io::Error::other)?
            .to_bytes()
            .to_vec();
        Ok((status, bytes))
    }

    pub async fn status(&self) -> Value {
        let (_, body) = self.request("GET", "/v1/status", Vec::new()).await.unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    pub async fn load(&self, name: &str, device: &str) -> u16 {
        let body =
            serde_json::to_vec(&serde_json::json!({ "name": name, "device": device })).unwrap();
        self.request("POST", "/v1/load", body).await.unwrap().0
    }

    pub async fn transcribe(&self, audio: &[f32], sample_rate: u32) -> (u16, Value) {
        self.transcribe_with_language(audio, sample_rate, None)
            .await
    }

    /// Like [`Self::transcribe`], with an explicit `language` in the request
    /// body — a BCP-47 tag or the reserved `auto`.
    pub async fn transcribe_with_language(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
    ) -> (u16, Value) {
        self.transcribe_with_context(audio, sample_rate, language, None, &[])
            .await
    }

    /// Like [`Self::transcribe_with_language`], with the dictation context a
    /// Super Voice daemon sends: `prompt` and `vocabulary`, as the JSON
    /// headers `x-voice-prompt` and `x-voice-vocabulary`, each left out when
    /// empty.
    pub async fn transcribe_with_context(
        &self,
        audio: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        prompt: Option<&str>,
        vocabulary: &[&str],
    ) -> (u16, Value) {
        let mut headers = Vec::new();
        if let Some(prompt) = prompt {
            headers.push(("x-voice-prompt", serde_json::to_string(prompt).unwrap()));
        }
        if !vocabulary.is_empty() {
            headers.push((
                "x-voice-vocabulary",
                serde_json::to_string(vocabulary).unwrap(),
            ));
        }
        let mut payload = serde_json::json!({ "audio_data": audio, "sample_rate": sample_rate });
        if let Some(lang) = language {
            payload["language"] = serde_json::Value::String(lang.to_string());
        }
        let body = serde_json::to_vec(&payload).unwrap();
        let (status, body) = self
            .request_with_headers("POST", "/v1/transcribe", body, &headers)
            .await
            .unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    /// `POST /v1/transcribe` with a whole request body of the caller's own.
    pub async fn transcribe_body(&self, payload: &Value) -> (u16, Value) {
        let body = serde_json::to_vec(payload).unwrap();
        let (status, body) = self.request("POST", "/v1/transcribe", body).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    /// Poll `/v1/status` until `state` is one of `wanted`, or panic on timeout.
    pub async fn wait_for_state(&self, wanted: &[&str], timeout: Duration) -> Value {
        let deadline = Instant::now() + timeout;
        loop {
            let s = self.status().await;
            if let Some(state) = s.get("state").and_then(Value::as_str)
                && wanted.contains(&state)
            {
                return s;
            }
            assert!(
                Instant::now() < deadline,
                "state not in {wanted:?} within {timeout:?}; last = {s}"
            );
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        #[cfg(unix)]
        let _ = std::fs::remove_file(&self.socket);
    }
}

/// Spawn `command` serving a Unix socket called `name` in the temp folder,
/// named to it as `<prefix>_BACKEND_SOCKET`. Returns the child and the socket.
#[cfg(unix)]
fn spawn_serving(command: &mut Command, prefix: &str, name: &str) -> (Child, PathBuf) {
    let socket = std::env::temp_dir().join(name);
    let _ = std::fs::remove_file(&socket);
    let child = command
        .env(format!("{prefix}_BACKEND_SOCKET"), &socket)
        .spawn()
        .expect("spawn backend binary");
    (child, socket)
}

/// Spawn `command` serving the pipe `\\.\pipe\<name>`, as the daemon does:
/// create the pipe's first instance here, let the child inherit it, and name
/// its handle in `<prefix>_BACKEND_PIPE_HANDLE`. Returns the child and the
/// pipe.
///
/// The instance is made with `CreateNamedPipeW` rather than tokio, as the
/// daemon makes it: tokio would tie it to this process's completion port, and
/// a handle can be tied to one port only, so the backend could not serve it.
#[cfg(windows)]
fn spawn_serving(command: &mut Command, prefix: &str, name: &str) -> (Child, PathBuf) {
    use std::os::windows::ffi::OsStrExt as _;
    use std::os::windows::io::{FromRawHandle as _, OwnedHandle};
    use std::sync::Mutex;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAG_OVERLAPPED, PIPE_ACCESS_DUPLEX,
    };
    use windows_sys::Win32::System::Pipes::{
        CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE,
        PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
    };

    /// tokio's own buffer size for a pipe instance.
    const PIPE_BUFFER: u32 = 65_536;
    /// A child inherits every inheritable handle, so one spawn at a time:
    /// each backend gets only its own pipe.
    static SPAWN: Mutex<()> = Mutex::new(());

    let pipe = PathBuf::from(format!(r"\\.\pipe\{name}"));
    let wide: Vec<u16> = pipe.as_os_str().encode_wide().chain(Some(0)).collect();
    let inheritable = SECURITY_ATTRIBUTES {
        nLength: u32::try_from(std::mem::size_of::<SECURITY_ATTRIBUTES>()).unwrap(),
        lpSecurityDescriptor: std::ptr::null_mut(),
        bInheritHandle: 1,
    };
    let _one_at_a_time = SPAWN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: `wide` is NUL terminated, and `inheritable` outlives the call.
    let handle = unsafe {
        CreateNamedPipeW(
            wide.as_ptr(),
            PIPE_ACCESS_DUPLEX | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_UNLIMITED_INSTANCES,
            PIPE_BUFFER,
            PIPE_BUFFER,
            0,
            &raw const inheritable,
        )
    };
    assert_ne!(
        handle,
        INVALID_HANDLE_VALUE,
        "create the pipe {}: {}",
        pipe.display(),
        std::io::Error::last_os_error()
    );
    // SAFETY: `handle` is the instance just made, and nothing else owns it.
    let first = unsafe { OwnedHandle::from_raw_handle(handle) };
    let child = command
        .env(format!("{prefix}_BACKEND_SOCKET"), &pipe)
        .env(
            format!("{prefix}_BACKEND_PIPE_HANDLE"),
            (handle as usize).to_string(),
        )
        .spawn()
        .expect("spawn backend binary");
    // The child has its own copy now.
    drop(first);
    (child, pipe)
}

/// Connect to the backend's Unix socket.
#[cfg(unix)]
async fn connect(socket: &Path) -> std::io::Result<UnixStream> {
    UnixStream::connect(socket).await
}

/// Connect to the backend's pipe, waiting while every instance is busy.
#[cfg(windows)]
async fn connect(pipe: &Path) -> std::io::Result<tokio::net::windows::named_pipe::NamedPipeClient> {
    use tokio::net::windows::named_pipe::ClientOptions;
    use windows_sys::Win32::Foundation::ERROR_PIPE_BUSY;

    loop {
        match ClientOptions::new().open(pipe) {
            Err(e)
                if e.raw_os_error().and_then(|c| u32::try_from(c).ok())
                    == Some(ERROR_PIPE_BUSY) =>
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            result => return result,
        }
    }
}
