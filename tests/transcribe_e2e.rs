// SPDX-License-Identifier: GPL-3.0-only
//! Gated real-model E2E over the `/v1` socket. Provision `models/whisper-tiny`
//! under SUPER_VOICE_BACKEND_DIR, then run (Whisper runs on CPU, so no GPU needed):
//!   SUPER_VOICE_TEST_WHISPER=1 SUPER_VOICE_BACKEND_DIR=<dir> \
//!   cargo test --test transcribe_e2e -- --nocapture
//!
//! The model loads on the CPU; set SUPER_VOICE_TEST_DEVICE=<device> (e.g.
//! `metal` or `cuda`) to load on a GPU instead, which also asserts the backend
//! reports that device rather than falling back to the CPU.
//!
//! Audio defaults to the bundled tests/data/jfk.wav; override with
//! SUPER_VOICE_TEST_AUDIO=<wav>. Set SUPER_VOICE_TEST_EXPECT=<substr> to assert the
//! transcription contains a phrase (the bundled clip is the JFK "ask not" line).

#![allow(clippy::doc_markdown)] // env var names in shell-command doc comment

mod common;
use common::Backend;
use std::path::PathBuf;
use std::time::Duration;

fn read_wav_mono_f32(path: &str) -> (Vec<f32>, u32) {
    let mut reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| f32::from(s.expect("sample")) / f32::from(i16::MAX))
            .collect(),
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.expect("sample"))
            .collect(),
    };
    (samples, spec.sample_rate)
}

/// The device the real-model tests load on: `SUPER_VOICE_TEST_DEVICE`, or the CPU.
fn test_device() -> String {
    std::env::var("SUPER_VOICE_TEST_DEVICE").unwrap_or_else(|_| "cpu".to_string())
}

/// Load `whisper-tiny` on [`test_device`], wait for ready, and check the backend
/// landed on that device.
async fn load_ready(backend: &Backend) {
    let device = test_device();
    assert_eq!(backend.load("whisper-tiny", &device).await, 202);
    let status = backend
        .wait_for_state(&["ready"], Duration::from_mins(10))
        .await;
    assert_eq!(
        status["device"], device,
        "model loaded on {} instead of {device}",
        status["device"]
    );
}

#[tokio::test]
async fn transcribe_real_model() {
    if std::env::var("SUPER_VOICE_TEST_WHISPER").is_err() {
        return; // self-skip unless explicitly enabled
    }
    let backend_dir = PathBuf::from(
        std::env::var("SUPER_VOICE_BACKEND_DIR")
            .expect("SUPER_VOICE_BACKEND_DIR (must contain models/whisper-tiny)"),
    );
    assert!(
        backend_dir.join("models/whisper-tiny").exists(),
        "provision models/whisper-tiny under SUPER_VOICE_BACKEND_DIR first"
    );
    let audio_path = std::env::var("SUPER_VOICE_TEST_AUDIO")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jfk.wav").to_string());

    let backend = Backend::spawn(&backend_dir).await;
    load_ready(&backend).await;

    let (samples, sr) = read_wav_mono_f32(&audio_path);
    let (code, body) = backend.transcribe(&samples, sr).await;
    assert_eq!(code, 200, "transcribe failed: {body}");
    let text = body["transcription"].as_str().unwrap_or("");
    println!("=== WHISPER TRANSCRIPTION ===\n{text}\n=============================");
    assert!(!text.trim().is_empty(), "expected non-empty transcription");
    if let Ok(expect) = std::env::var("SUPER_VOICE_TEST_EXPECT") {
        assert!(
            text.to_lowercase().contains(&expect.to_lowercase()),
            "transcription {text:?} did not contain {expect:?}"
        );
    }
}

/// `language=auto` on a multilingual model auto-detects the language instead of
/// erroring (the old `unsupported_language` path). The bundled clip is English,
/// so detection should land on English and still produce the expected phrase.
#[tokio::test]
async fn auto_detect_real_model() {
    if std::env::var("SUPER_VOICE_TEST_WHISPER").is_err() {
        return; // self-skip unless explicitly enabled
    }
    let backend_dir = PathBuf::from(
        std::env::var("SUPER_VOICE_BACKEND_DIR")
            .expect("SUPER_VOICE_BACKEND_DIR (must contain models/whisper-tiny)"),
    );
    let audio_path = std::env::var("SUPER_VOICE_TEST_AUDIO")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jfk.wav").to_string());

    let backend = Backend::spawn(&backend_dir).await;
    load_ready(&backend).await;

    let (samples, sr) = read_wav_mono_f32(&audio_path);
    let (code, body) = backend
        .transcribe_with_language(&samples, sr, Some("auto"))
        .await;
    assert_eq!(code, 200, "auto transcribe failed: {body}");
    let text = body["transcription"].as_str().unwrap_or("");
    println!("=== WHISPER AUTO TRANSCRIPTION ===\n{text}\n==================================");
    assert!(!text.trim().is_empty(), "expected non-empty transcription");
    assert!(
        text.to_lowercase().contains("ask not"),
        "auto-detect should transcribe the English clip; got {text:?}"
    );
}
