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
//!
//! The ignored tests below need none of that: each downloads its model from
//! Hugging Face into a per-user cache directory on first run, reuses it after,
//! and loads it on the CPU. Opt in with `cargo test -- --ignored`.

#![allow(clippy::doc_markdown)] // env var names in shell-command doc comment

mod common;
use common::Backend;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use reqwest::blocking::Client;

/// The bundled clip: the JFK "ask not" line, 16 kHz mono.
const JFK: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jfk.wav");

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

/// The backend directory the ignored tests serve: their models are cached in
/// its `models/<name>`, where the backend loads them from.
fn cache_backend_dir() -> PathBuf {
    dirs::cache_dir()
        .expect("cache dir")
        .join("super-voice-whisper-test")
}

/// Download `repo`'s model from Hugging Face into `models/<name>` under
/// [`cache_backend_dir`], unless it is there already.
fn ensure_model(name: &str, repo: &str) {
    let dir = cache_backend_dir().join("models").join(name);
    fs::create_dir_all(&dir).unwrap();
    let client = Client::builder()
        .timeout(Duration::from_mins(10))
        .build()
        .unwrap();
    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        let dest = dir.join(file);
        if dest.exists() && fs::metadata(&dest).unwrap().len() > 0 {
            continue;
        }
        let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
        eprintln!("downloading {url}");
        let mut resp = client.get(&url).send().unwrap().error_for_status().unwrap();
        // Tests sharing a model may download it at once; each writes its own
        // temporary file, and the last rename wins with identical bytes.
        let tmp = dir.join(format!(
            ".{file}.{}.{:?}.tmp",
            std::process::id(),
            std::thread::current().id()
        ));
        let mut out = fs::File::create(&tmp).unwrap();
        resp.copy_to(&mut out).unwrap();
        out.flush().unwrap();
        fs::rename(&tmp, &dest).unwrap();
    }
}

/// Spawn the backend on [`cache_backend_dir`] with `repo`'s model downloaded
/// as `name`, load it on the CPU, and wait until it is ready.
async fn ready_on_cpu(name: &'static str, repo: &'static str) -> Backend {
    tokio::task::spawn_blocking(move || ensure_model(name, repo))
        .await
        .unwrap();
    let backend = Backend::spawn(&cache_backend_dir()).await;
    assert_eq!(backend.load(name, "cpu").await, 202);
    let status = backend
        .wait_for_state(&["ready", "error"], Duration::from_mins(10))
        .await;
    assert_eq!(status["state"], "ready", "{name} did not load: {status}");
    backend
}

/// The transcription of a successful `/v1/transcribe`.
fn transcription(code: u16, body: &serde_json::Value) -> String {
    assert_eq!(code, 200, "transcribe failed: {body}");
    body["transcription"].as_str().unwrap_or("").to_string()
}

#[tokio::test]
#[ignore = "pulls ~75 MB of weights and runs CPU inference"]
async fn transcribes_tiny() {
    let backend = ready_on_cpu("whisper-tiny", "openai/whisper-tiny").await;
    let (samples, sr) = read_wav_mono_f32(JFK);
    let (code, body) = backend.transcribe(&samples, sr).await;
    let text = transcription(code, &body);
    eprintln!("tiny: {text:?}");
    let lower = text.to_lowercase();
    assert!(!text.trim().is_empty(), "tiny produced empty output");
    assert!(
        lower.contains("ask not") || lower.contains("country"),
        "tiny output should reference the JFK quote; got {text:?}"
    );

    // A multilingual model has a token for each language it knows, and
    // refuses one it has none for. `transcribes_tiny_en` sends the same.
    let (code, body) = backend
        .transcribe_with_language(&samples, sr, Some("tlh"))
        .await;
    assert_eq!(code, 400, "{body}");
    assert_eq!(body["message"], "unsupported_language");
}

#[tokio::test]
#[ignore = "pulls ~75 MB of weights and runs CPU inference"]
async fn transcribes_tiny_en() {
    let backend = ready_on_cpu("whisper-tiny.en", "openai/whisper-tiny.en").await;
    let (samples, sr) = read_wav_mono_f32(JFK);
    // A `.en` model is English-only: its prompt carries no language token,
    // so a language no Whisper model knows still transcribes, in English,
    // where `transcribes_tiny` sees the multilingual model refuse it.
    let (code, body) = backend
        .transcribe_with_language(&samples, sr, Some("tlh"))
        .await;
    let text = transcription(code, &body);
    eprintln!("tiny.en: {text:?}");
    let lower = text.to_lowercase();
    assert!(!text.trim().is_empty(), "tiny.en produced empty output");
    assert!(
        lower.contains("ask not") || lower.contains("country"),
        "tiny.en output should reference the JFK quote; got {text:?}"
    );
}

/// The context steers the decode but is not part of what comes back.
#[tokio::test]
#[ignore = "pulls ~75 MB of weights and runs CPU inference"]
async fn the_context_does_not_leak_into_the_transcript() {
    let backend = ready_on_cpu("whisper-tiny", "openai/whisper-tiny").await;
    let (samples, sr) = read_wav_mono_f32(JFK);
    // Folded into "Kennedy, Americans. A speech to the nation.".
    let (code, body) = backend
        .transcribe_with_context(
            &samples,
            sr,
            Some("en"),
            Some("A speech to the nation."),
            &["Kennedy", "Americans"],
        )
        .await;
    let text = transcription(code, &body);
    eprintln!("tiny with context: {text:?}");
    let lower = text.to_lowercase();
    assert!(
        lower.contains("ask not") || lower.contains("country"),
        "still the JFK quote; got {text:?}"
    );
    assert!(
        !lower.contains("speech to the nation"),
        "the prompt must not come back as transcript; got {text:?}"
    );
}

/// A recording longer than one 30 s window is written once, all of it. A
/// second and a half of silence, then the bundled clip three times, is 34.5 s
/// with the third "what your country can do for you" across second 30 and a
/// pause before it. Cut at second 30, whisper-tiny wrote the sentence a
/// fourth time and "can do for you" twice where the windows met; on the same
/// kind of recording large-v3-turbo left out the words before second 30.
#[tokio::test]
#[ignore = "pulls ~75 MB of weights and runs CPU inference"]
async fn a_recording_longer_than_a_window_keeps_its_words() {
    let backend = ready_on_cpu("whisper-tiny", "openai/whisper-tiny").await;
    let (clip, sr) = read_wav_mono_f32(JFK);
    let mut samples = vec![0.0; 3 * sr as usize / 2];
    samples.extend(clip.repeat(3));
    let (code, body) = backend
        .transcribe_with_language(&samples, sr, Some("en"))
        .await;
    let text = transcription(code, &body);
    eprintln!("tiny, the clip three times: {text:?}");
    let words: String = text
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect();
    let words = words.split_whitespace().collect::<Vec<_>>().join(" ");
    for phrase in [
        "ask not what your country can do for you",
        "ask what you can do for your country",
    ] {
        assert_eq!(
            words.matches(phrase).count(),
            3,
            "{phrase:?} is said three times; got {text:?}"
        );
    }
}

/// Asked for words, the real model answers them as the contract has them:
/// lined up with the transcript, each confidence from 0 to 1, and at most
/// three alternatives, each a whole word. Checking the guesses changes no
/// word of the transcript, over two windows. The clip is played three times
/// with noise, so that the model has guesses to check.
#[tokio::test]
#[ignore = "pulls ~75 MB of weights and runs CPU inference"]
async fn words_come_back_as_the_contract_has_them() {
    let backend = ready_on_cpu("whisper-tiny", "openai/whisper-tiny").await;
    let (samples, sr) = read_wav_mono_f32(JFK);
    let mut seed = 0x2545_f491_u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        #[allow(clippy::cast_precision_loss)]
        let unit = (seed >> 8) as f32 / (1u32 << 24) as f32;
        (unit - 0.5) * 0.12
    };
    let audio: Vec<f32> = samples
        .iter()
        .chain(&samples)
        .chain(&samples)
        .map(|s| s + noise())
        .collect();
    let plain = serde_json::json!({ "audio_data": audio, "sample_rate": sr, "language": "en" });
    let mut asked = plain.clone();
    asked["options"] = serde_json::json!({ "words": true });

    let (code, without) = backend.transcribe_body(&plain).await;
    let text = transcription(code, &without);
    assert!(without.get("words").is_none(), "{without}");
    let (code, with) = backend.transcribe_body(&asked).await;
    assert_eq!(
        transcription(code, &with),
        text,
        "asking for words changed the text"
    );
    eprintln!("words: {}", with["words"]);

    let words = with["words"].as_array().expect("words");
    assert!(
        words
            .iter()
            .map(|w| w["text"].as_str().unwrap())
            .eq(text.split_whitespace()),
        "the words line up with the transcript"
    );
    let mut guesses = 0;
    for word in words {
        let object = word.as_object().unwrap();
        assert!(
            object
                .keys()
                .all(|k| ["text", "confidence", "alternatives"].contains(&k.as_str())),
            "{word}"
        );
        let confidence = word["confidence"].as_f64().unwrap();
        assert!((0.0..=1.0).contains(&confidence), "{word}");
        if let Some(alternatives) = word.get("alternatives") {
            let alternatives = alternatives.as_array().unwrap();
            assert!((1..=3).contains(&alternatives.len()), "{word}");
            for guess in alternatives {
                let guess = guess.as_str().unwrap();
                assert!(
                    !guess.is_empty() && !guess.contains(char::is_whitespace),
                    "{word}"
                );
            }
            guesses += alternatives.len();
        }
    }
    eprintln!("{} words, {guesses} alternatives", words.len());
}
