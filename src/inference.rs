// SPDX-License-Identifier: GPL-3.0-only
//! The engine the `/v1` handlers drive: which device to run on, where the
//! files are, how a request becomes a prompt, and how the tokens that come
//! back become a transcript and its words. The model is in
//! [`crate::whisper`].
//!
//! Two choices carried over from the candle backend:
//!
//! 1. The decoder prompt is built by model capability — `.en` variants get
//!    `[sot, no_timestamps]` (no language or task token), as OpenAI's decoder
//!    builds it.
//! 2. Any non-empty decode is accepted.
//!
//! The user's dictation context, when there is one, is the decoder's previous
//! text: `<|startofprev|>` and its tokens ahead of the start-of-transcript
//! sequence, as OpenAI's decoder places an `initial_prompt`. Only the tokens
//! decoded after that sequence are the transcription.
//!
//! Decoding is greedy. The candle backend retried an empty decode at five
//! temperatures, but chose the argmax at every one, so each retry decoded the
//! same tokens again: one decode gives the same transcript.
//!
//! Audio is read in 30 s windows, each padded with silence, as OpenAI's
//! decoder reads the end of a clip. A recording longer than one window is cut
//! where it is quiet, not every 30 s, and each window is decoded on its own:
//! see [`crate::whisper::audio`] for why.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use burn::prelude::*;
use burn::tensor::DType;
use log::{debug, info, warn};
use tokenizers::Tokenizer;

use crate::context;
use crate::progress::{self, Finish, Measure, Phase, Report, Step, Tracker};
use crate::whisper::audio::{self, CHUNK_FRAMES, SAMPLE_RATE};
use crate::whisper::config::WhisperConfig;
use crate::whisper::decode::{Fed, StepDecoder, TOP_K, finish_read, start_read};
use crate::whisper::model::{Checkpoint, DecoderState};
use crate::whisper::{self, Precision};
use crate::words::{self, Guess, Scored, TokenBytes, Word};

const SOT_TOKEN: &str = "<|startoftranscript|>";
const EOT_TOKEN: &str = "<|endoftext|>";
const NO_TIMESTAMPS_TOKEN: &str = "<|notimestamps|>";
const TRANSCRIBE_TOKEN: &str = "<|transcribe|>";
/// The token that opens the previous text a decode is conditioned on.
const STARTOFPREV_TOKEN: &str = "<|startofprev|>";

/// ISO codes Whisper multilingual models can emit. Used to restrict the
/// language-detection logits to `<|lang|>` tokens; mirrors the model card and
/// the backend manifest's `supported_languages`.
const WHISPER_LANGS: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// Where CubeCL keeps compiled kernels and the loader its blocks, when the
/// daemon grants a place.
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

// What a cold warm-up is expected to write to the kernel cache (see
// [`expected_cache_entries`]). Estimates, from the Qwen ASR backend's counts
// on the same Burn scaled to Whisper's smaller set of shapes, until a cold
// load of each is counted: the load logs what its warm-up wrote.
const CUDA_ENTRIES: u64 = 1300;
const ROCM_ENTRIES: u64 = 500;
const METAL_ENTRIES: u64 = 350;
const VULKAN_ENTRIES: u64 = 600;

/// The entries a first load's warm-up writes to the kernel cache, which is
/// what its `building_kernels` progress is measured against: tuning results
/// and compiled kernels both. Only the pace of the bar rides on it; past the
/// estimate it slows down short of the end rather than stopping (see
/// [`crate::progress`]).
fn expected_cache_entries(device_name: &str) -> u64 {
    match device_name {
        "cuda" => CUDA_ENTRIES,
        "rocm" => ROCM_ENTRIES,
        "metal" => METAL_ENTRIES,
        _ => VULKAN_ENTRIES,
    }
}

/// Where a load records that `model` finished a warm-up on `device_name`,
/// with `weights` (see [`Precision::weights_id`]) and this build, so that the
/// next such load is not an initial setup. It sits beside the kernels it
/// vouches for, so clearing the cache clears it too. `None` on the CPU, which
/// builds no kernels, and without a cache directory, where every load builds
/// them.
///
/// Named by the binary's build ID, which is what CubeCL keys its compiled
/// kernels on: any rebuild, a release that keeps its version included,
/// recompiles all of them, and should say so. Without a build ID the crate
/// version stands in; every release asset has one, the GNU build ID on Linux
/// and `LC_UUID` on macOS.
fn warm_marker(model: &str, device_name: &str, weights: &str) -> Option<PathBuf> {
    if device_name == "cpu" {
        return None;
    }
    let build = buildid::build_id().map_or_else(
        || env!("CARGO_PKG_VERSION").to_string(),
        |id| {
            id.iter().fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            })
        },
    );
    CACHE_DIR.get().map(|dir| {
        dir.join("whisper-warm")
            .join(format!("{model}-{device_name}-{weights}-{build}"))
    })
}

/// Writes `marker`, if there is one, recording a finished warm-up.
fn mark_warm(marker: Option<&Path>) {
    let Some(marker) = marker else {
        return;
    };
    let written = marker
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(marker, b""));
    if let Err(e) = written {
        warn!("could not mark {} warm: {e}", marker.display());
    }
}

/// A first load builds its kernels; a later one, or any on the CPU, only
/// warms up.
fn phase_for(marker: Option<&Path>, device_name: &str) -> Phase {
    if device_name == "cpu" || marker.is_some_and(Path::exists) {
        Phase::Loading
    } else {
        Phase::InitialSetup
    }
}

/// The cache depths the warm-up steps at, for a cache of `capacity`
/// positions: from [`whisper::decode::MIN_DEPTH`], doubling, to the capacity.
fn warm_up_depths(capacity: usize) -> Vec<usize> {
    let mut depths = Vec::new();
    let mut depth = whisper::decode::MIN_DEPTH.min(capacity);
    loop {
        depths.push(depth);
        if depth >= capacity {
            return depths;
        }
        depth = (depth * 2).min(capacity);
    }
}

/// The positions a prompt that carries context is padded to on a GPU when
/// it fits, and otherwise to the longest such prompt (see
/// [`WhisperEngine::padded_len`]). A dictation context of a prompt line and a
/// few terms fits; the longest is for one that fills the decoder's half of
/// the context.
const SHORT_CONTEXT_PROMPT: usize = 64;

/// Whether a request asks for its words (`options.words`): only `true` does.
/// Anything else, absent included, asks for nothing, as an option this
/// backend does not know.
#[must_use]
pub fn words_wanted(value: Option<&serde_json::Value>) -> bool {
    matches!(value, Some(serde_json::Value::Bool(true)))
}

/// A transcription and, when asked for and traceable, its words.
#[derive(Debug, Clone, Default)]
pub struct Transcript {
    pub text: String,
    pub words: Option<Vec<Word>>,
}

/// The most memory one of CubeCL's throughput probes may take. Without a bound
/// a first load's bandwidth probes allocate two buffers of 1 GiB each on top of
/// the model.
const MAX_PROBE_BYTES: u64 = 128 * 1024 * 1024;

/// The most scratch a tune reads before each timing, to clear the GPU's
/// last-level cache. No GPU runtime reports that cache's size, so without a
/// bound the read is 256 MiB, held on top of the model while a first load
/// tunes. 64 MiB is still more than the last-level cache of most GPUs.
const MAX_COLD_READ_BYTES: u64 = 64 * 1024 * 1024;

/// The most memory an attention candidate may ask for its partial results and
/// still be raced. An attention split along its keys keeps one for each split,
/// and a tune holds enough for the largest candidate it races.
const MAX_WORKSPACE_BYTES: u64 = 80 * 1024 * 1024;

/// The stack a CUDA thread keeps, and the most a raced candidate may spill to
/// it. The driver reserves the stack for every thread the GPU can hold: its
/// own default, 1 KiB, takes 123 MiB of an RTX 3090. A kernel that needs more
/// raises it when it launches, and a memory cleanup lowers it again.
const MIN_STACK_BYTES: u64 = 32;

/// Configure CubeCL: where it keeps compiled kernels, how much memory its
/// tuning may take, and which stream the work runs on. Must run before the
/// first device is created.
///
/// CubeCL compiles every kernel it meets at runtime and keeps them on disk so
/// only the first run of a build pays; left to itself it writes under
/// `$HOME`. It also gives every thread a stream with memory pools of its own,
/// and transcriptions run on tokio's blocking pool, whose idle threads exit:
/// one stream for everything keeps one set of pools.
pub fn configure_cubecl(cache_dir: Option<&Path>) {
    use burn::cubecl::config::{CacheConfig, CubeClRuntimeConfig, RuntimeConfig, StreamPolicy};

    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.compilation.cache = true;
    // What a first load's tuning may hold on top of the model. The
    // environment's own values, read above, win:
    // CUBECL_THROUGHPUT_PROBE_MAX_BYTES, CUBECL_AUTOTUNE_COLD_READ_MAX_BYTES,
    // CUBECL_AUTOTUNE_WORKSPACE_MAX_BYTES, CUBECL_MIN_STACK_BYTES and
    // CUBECL_MAX_RACED_SPILL_BYTES.
    config
        .throughput
        .max_probe_bytes
        .get_or_insert(MAX_PROBE_BYTES);
    config
        .autotune
        .max_cold_read_bytes
        .get_or_insert(MAX_COLD_READ_BYTES);
    config
        .autotune
        .max_workspace_bytes
        .get_or_insert(MAX_WORKSPACE_BYTES);
    if cfg!(feature = "cuda") {
        // One attention candidate spills 6984 bytes a thread: launching it in
        // a race would take 840 MiB of an RTX 3090.
        config
            .compilation
            .min_stack_bytes
            .get_or_insert(MIN_STACK_BYTES);
        config
            .compilation
            .max_raced_spill_bytes
            .get_or_insert(MIN_STACK_BYTES);
    }
    if let Some(dir) = cache_dir {
        config.environment.path = CacheConfig::Directory(dir.to_path_buf());
        let _ = CACHE_DIR.set(dir.to_path_buf());
    }
    config.streaming.policy = StreamPolicy::Single;
    if !CubeClRuntimeConfig::try_set(config) {
        warn!("the CubeCL configuration was already read; it keeps its defaults");
    }
}

/// The GPU this build was compiled for, and its name, when it has one.
#[allow(unreachable_code)]
fn gpu_device() -> Option<(Device, &'static str)> {
    #[cfg(feature = "cuda")]
    return Some((Device::cuda(0), "cuda"));
    #[cfg(all(not(feature = "cuda"), feature = "rocm"))]
    return Some((Device::rocm(0), "rocm"));
    #[cfg(all(not(feature = "cuda"), not(feature = "rocm"), feature = "vulkan"))]
    return Some((
        Device::vulkan(burn::prelude::DeviceKind::DefaultDevice),
        "vulkan",
    ));
    #[cfg(all(
        not(feature = "cuda"),
        not(feature = "rocm"),
        not(feature = "vulkan"),
        feature = "metal"
    ))]
    return Some((Device::metal(), "metal"));
    None
}

/// The CPU device, when this build carries one.
#[allow(unreachable_code)]
fn cpu_device() -> Option<Device> {
    #[cfg(feature = "cpu")]
    return Some(Device::flex());
    None
}

/// The accelerators this build runs on, spelled as the manifest's `accel`
/// spells them: the GPU [`gpu_device`] picks, then the CPU when the build
/// carries one, which [`select_device`] falls back to. `--built-for` prints
/// them, one per line, for the `build.json` that `just stage` writes.
#[must_use]
pub fn built_for() -> Vec<&'static str> {
    let gpu = if cfg!(feature = "cuda") {
        Some("cuda")
    } else if cfg!(feature = "rocm") {
        Some("rocm")
    } else if cfg!(feature = "vulkan") {
        Some("vulkan")
    } else if cfg!(feature = "metal") {
        Some("metal")
    } else {
        None
    };
    gpu.into_iter()
        .chain(cfg!(feature = "cpu").then_some("cpu"))
        .collect()
}

/// Whether `device` comes up: a first operation on it, a panic caught.
fn device_works(device: &Device) -> bool {
    let device = device.clone();
    std::panic::catch_unwind(move || {
        Tensor::<1>::from_data([1.0f32, 2.0], &device)
            .sum()
            .into_scalar::<f32>()
    })
    .is_ok_and(|sum| (sum - 3.0).abs() < 1e-6)
}

/// Picks the device a model loads on: the build's GPU unless the load asks
/// for the CPU or the GPU does not come up, then the CPU where the build has
/// one.
fn select_device(force_cpu: bool) -> Result<(Device, &'static str)> {
    if !force_cpu && let Some((device, name)) = gpu_device() {
        if device_works(&device) {
            info!("Whisper: using {name}");
            return Ok((device, name));
        }
        warn!("Whisper: the {name} device did not come up; trying the CPU");
    }
    let device = cpu_device().ok_or_else(|| anyhow!("this build has no CPU device"))?;
    info!("Whisper: using the CPU");
    Ok((device, "cpu"))
}

pub struct WhisperEngine {
    model: Checkpoint,
    steps: StepDecoder,
    tokenizer: Tokenizer,
    token_bytes: TokenBytes,
    device: Device,
    device_name: &'static str,
    dtype: DType,
    config: WhisperConfig,
    mel_filters: Vec<f32>,
    sot_token: u32,
    startofprev_token: u32,
    transcribe_token: Option<u32>,
    eot_token: u32,
    no_timestamps_token: u32,
    is_english_only: bool,
    /// Token ids of the `WHISPER_LANGS` `<|lang|>` codes present in this
    /// tokenizer; empty for `.en` models. Drives `auto` language detection.
    language_token_ids: Vec<u32>,
}

/// The float type and the precision of the weights on `device`: f16 on a GPU
/// that has it, and blocks where `burn-kquant` runs.
fn weights_for(device: &Device, device_name: &str) -> Result<(DType, Precision)> {
    let dtype = if device_name != "cpu" && device.supports_dtype(DType::F16) {
        DType::F16
    } else {
        DType::F32
    };
    let precision = if burn_kquant::available(device) {
        Precision::from_env().map_err(anyhow::Error::msg)?
    } else {
        Precision::DENSE
    };
    Ok((dtype, precision))
}

/// Reads the checkpoint `weights` into the model `config` describes, under
/// `tracker`'s `loading_weights` step, measured in the checkpoint's bytes.
fn load_weights(
    config: &WhisperConfig,
    weights: &Path,
    precision: Precision,
    dtype: DType,
    device: &Device,
    tracker: &Tracker<'_>,
) -> Result<Checkpoint> {
    let total = std::fs::metadata(weights)
        .with_context(|| format!("read {}", weights.display()))?
        .len();
    let read = Arc::new(AtomicU64::new(0));
    tracker.enter(
        Step::LoadingWeights,
        Measure::Count {
            done: Arc::clone(&read),
            total,
        },
    );
    whisper::load(
        config,
        weights,
        precision,
        dtype,
        CACHE_DIR.get().map(PathBuf::as_path),
        device,
        &read,
    )
    .map_err(anyhow::Error::msg)
    .context("load model weights")
}

impl WhisperEngine {
    /// Load a Whisper model from a directory containing `config.json`,
    /// `tokenizer.json`, and `model.safetensors` (and `generation_config.json`
    /// where `config.json` names no suppressed tokens), then warm it up.
    /// `model_name` is the wire name from the load request (e.g.
    /// `whisper-tiny.en`); a `.en` suffix marks the variant as English-only.
    /// We can't read this from the HF tokenizer: `openai/whisper-*.en` keeps
    /// the `<|en|>` token in `tokenizer.json` even though the model was trained
    /// never to emit it.
    ///
    /// Which weights are blocks is `WHISPER_WEIGHTS`'s (see
    /// [`Precision::parse`]), on a device that runs `burn-kquant`'s kernels.
    ///
    /// Reports how far it has got into `report` as it goes: the `phase`,
    /// `step` and `progress` of `GET /v1/status`. A GPU load whose kernels
    /// this build has not built yet is an initial setup, and its warm-up
    /// builds them.
    ///
    /// # Errors
    ///
    /// Returns an error if the model directory is missing expected files, no
    /// device comes up, the config/tokenizer can't be parsed, or weights fail
    /// to load or warm up.
    pub fn load_reporting(
        model_dir: &Path,
        model_name: &str,
        force_cpu: bool,
        report: &(dyn Fn(Report) + Sync),
    ) -> Result<Self> {
        let started = Instant::now();
        let (device, device_name) = select_device(force_cpu)?;
        let (dtype, precision) = weights_for(&device, device_name)?;
        let marker = warm_marker(model_name, device_name, &precision.weights_id(dtype));
        let phase = phase_for(marker.as_deref(), device_name);
        info!("Whisper: loading {model_name} ({phase:?})");
        let tracker = Tracker::new(phase, report);
        // Samples the load beside it. `Finish` stops the sampler however the
        // load ends, a panic included: the scope waits for it before it lets
        // a panic through.
        let engine = std::thread::scope(|scope| {
            scope.spawn(|| tracker.run());
            let _finish = Finish(&tracker);
            Self::load_tracked(
                model_dir,
                model_name,
                (device, device_name),
                (dtype, precision),
                phase,
                &tracker,
            )
        })?;
        mark_warm(marker.as_deref());
        info!("Whisper loaded in {:.1} s", started.elapsed().as_secs_f32());
        Ok(engine)
    }

    /// [`Self::load_reporting`] on `device`, with `weights`, under `tracker`.
    fn load_tracked(
        model_dir: &Path,
        model_name: &str,
        (device, device_name): (Device, &'static str),
        (dtype, precision): (DType, Precision),
        phase: Phase,
        tracker: &Tracker<'_>,
    ) -> Result<Self> {
        let started = Instant::now();
        let files = resolve_files(model_dir)?;
        let is_english_only = is_english_only_model(model_name);
        let config = WhisperConfig::read(model_dir)?;
        let mel_filters = audio::mel_filters(config.num_mel_bins).ok_or_else(|| {
            anyhow!(
                "unsupported num_mel_bins {}; Whisper uses 80 or 128",
                config.num_mel_bins
            )
        })?;

        let tokenizer =
            Tokenizer::from_file(&files.tokenizer).map_err(|e| anyhow!("load tokenizer: {e}"))?;
        let token = |name: &str| {
            tokenizer
                .token_to_id(name)
                .ok_or_else(|| anyhow!("missing {name} token"))
        };
        let sot_token = token(SOT_TOKEN)?;
        let eot_token = token(EOT_TOKEN)?;
        let no_timestamps_token = token(NO_TIMESTAMPS_TOKEN)?;
        let startofprev_token = token(STARTOFPREV_TOKEN)?;
        let transcribe_token = if is_english_only {
            None
        } else {
            Some(token(TRANSCRIBE_TOKEN)?)
        };
        // Precompute the language-token ids once so `auto` detection can mask
        // the decoder logits to just `<|lang|>` candidates.
        let language_token_ids = if is_english_only {
            Vec::new()
        } else {
            WHISPER_LANGS
                .iter()
                .filter_map(|c| tokenizer.token_to_id(&format!("<|{c}|>")))
                .collect()
        };
        // Every token from `<|endoftext|>` on is special.
        let token_bytes = TokenBytes::new(&tokenizer, eot_token);

        let model = load_weights(&config, &files.weights, precision, dtype, &device, tracker)?;
        let (blocks, projections) = model.blocks_count();
        info!(
            "Whisper model read in {:.1} s on {device_name} ({dtype:?}, {}: {blocks} of \
             {projections} projections and {} head as blocks; english_only={is_english_only})",
            started.elapsed().as_secs_f32(),
            precision.tag(),
            if model.head_is_blocks() { "the" } else { "no" },
        );
        let chooser =
            whisper::decode::Chooser::new(config.vocab_size, &config.suppress_tokens, &device);
        let steps = StepDecoder::new(
            &model.model.decoder,
            chooser,
            DecoderState::new(&config, dtype, &device),
            &device,
        );
        let mut engine = Self {
            model,
            steps,
            tokenizer,
            token_bytes,
            device,
            device_name,
            dtype,
            config,
            mel_filters,
            sot_token,
            startofprev_token,
            transcribe_token,
            eot_token,
            no_timestamps_token,
            is_english_only,
            language_token_ids,
        };
        engine.warm_up_tracked(phase, tracker)?;
        Ok(engine)
    }

    /// The load's warm-up (see [`Self::warm_up`]), under `tracker`: on an
    /// initial setup it builds the kernels, measured in the entries it writes
    /// to the kernel cache, and on a later load it finds them there, measured
    /// in the parts of the warm-up done.
    fn warm_up_tracked(&mut self, phase: Phase, tracker: &Tracker<'_>) -> Result<()> {
        let warm = Instant::now();
        let entries = progress::cache_entries();
        let done = Arc::new(AtomicU64::new(0));
        match phase {
            Phase::InitialSetup => tracker.enter(
                Step::BuildingKernels,
                Measure::cache_entries(expected_cache_entries(self.device_name)),
            ),
            Phase::Loading => tracker.enter(
                Step::WarmingUp,
                Measure::Count {
                    done: Arc::clone(&done),
                    total: self.warm_up_units(),
                },
            ),
        }
        let warmed = self.warm_up(&done).context("warming up");
        // The warm-up's longest clips need more scratch than most requests,
        // and on a first load its tuning benchmarked every candidate kernel:
        // the pools would keep all of it for the process.
        self.release_memory();
        warmed?;
        // What `expected_cache_entries` is calibrated against, on a cold load.
        info!(
            "Whisper warmed up in {:.1} s ({} steps captured, {} kernel-cache entries written)",
            warm.elapsed().as_secs_f32(),
            self.steps.captures(),
            progress::cache_entries().saturating_sub(entries),
        );
        Ok(())
    }

    pub fn device_label(&self) -> &'static str {
        self.device_name
    }

    /// Compiles, tunes and captures what a transcription runs, so that no
    /// request pays for it: the encoder over a window, a prompt, and a step,
    /// scored and not, at every depth of the cache. The steps write keys and
    /// values past the prompt, which a request's own steps overwrite before
    /// they read them.
    ///
    /// The prompts are every shape a request's can take (see
    /// [`Self::padded_len`]): the start of transcript alone, then with the
    /// shortest and the longest dictation context, and the start of
    /// transcript that detects the language. A GPU tunes its kernels for
    /// each, which on a cold cache would otherwise land on the first
    /// dictation that carries a context.
    ///
    /// Counts each part done into `done`, [`Self::warm_up_units`] of them in
    /// all.
    fn warm_up(&mut self, done: &AtomicU64) -> Result<()> {
        let silence = vec![0f32; SAMPLE_RATE as usize];
        let windows = audio::windows(&silence, &self.mel_filters, self.config.num_mel_bins);
        self.encode(windows.window(0));
        done.fetch_add(1, Ordering::Relaxed);
        if !self.is_english_only {
            self.detect_language()?;
            done.fetch_add(1, Ordering::Relaxed);
        }
        for context in self.warm_up_contexts() {
            let prompt = self.sequence(&vec![self.eot_token; context], Some("en"))?;
            self.prompt(&prompt, false)?;
            done.fetch_add(1, Ordering::Relaxed);
        }
        let prompt = self.sequence(&[], Some("en"))?;
        let depths = warm_up_depths(self.steps.capacity());
        for scored in [false, true] {
            let first = self.prompt(&prompt, scored)?;
            done.fetch_add(1, Ordering::Relaxed);
            for &depth in &depths {
                let next = self.steps.enqueue(depth - 1, Fed::Host(first), scored);
                finish_read(start_read(next)).map_err(anyhow::Error::msg)?;
                done.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// The context lengths, in tokens, the warm-up prompts with: one for each
    /// padded shape (see [`Self::padded_len`]). None on the CPU, which tunes
    /// nothing and pads nothing.
    fn warm_up_contexts(&self) -> Vec<usize> {
        if self.device_name == "cpu" {
            return Vec::new();
        }
        let mut contexts = vec![1, self.max_context_tokens()];
        contexts.dedup_by_key(|&mut context| self.padded_len(self.bare_prompt_len() + 1 + context));
        contexts
    }

    /// The parts of [`Self::warm_up`]: the encoder, the language detection
    /// of a multilingual model, a prompt with each context, then for scored
    /// and not, the prompt and a step at each depth.
    fn warm_up_units(&self) -> u64 {
        let depths = warm_up_depths(self.steps.capacity()).len() as u64;
        1 + u64::from(!self.is_english_only)
            + self.warm_up_contexts().len() as u64
            + 2 * (1 + depths)
    }

    /// The most tokens of dictation context a prompt carries: half the
    /// decoder's context, less the `<|startofprev|>` that opens them, as
    /// OpenAI's decoder keeps.
    fn max_context_tokens(&self) -> usize {
        self.config.max_target_positions / 2 - 1
    }

    /// The length of a prompt with no context: `<|startoftranscript|>`, the
    /// language and the task on a multilingual model, `<|notimestamps|>`.
    fn bare_prompt_len(&self) -> usize {
        if self.is_english_only { 2 } else { 4 }
    }

    /// The positions a prompt of `len` runs over (see [`Decoder::prompt`]).
    ///
    /// GPU kernels are tuned for each power of two a prompt's length reaches,
    /// minutes of work on a cold cache, which the warm-up can only do for
    /// lengths it runs. So on a GPU a prompt that carries context is padded
    /// to [`SHORT_CONTEXT_PROMPT`] positions, or to the longest a context
    /// makes when it is longer: with the prompt without one, three shapes
    /// serve every request. The CPU tunes nothing, and runs a prompt at its
    /// own length.
    ///
    /// [`Decoder::prompt`]: crate::whisper::model::Decoder::prompt
    fn padded_len(&self, len: usize) -> usize {
        if self.device_name == "cpu" || len <= self.bare_prompt_len() {
            return len;
        }
        let longest =
            (self.bare_prompt_len() + 1 + self.max_context_tokens()).min(self.steps.capacity());
        if len <= SHORT_CONTEXT_PROMPT.min(longest) {
            SHORT_CONTEXT_PROMPT.min(longest)
        } else {
            longest.max(len)
        }
    }

    /// Hand the device memory nothing holds any more back to the driver.
    ///
    /// The pools keep the pages a request's activations lived in, so an idle
    /// backend would otherwise hold its largest request's working memory on
    /// top of the weights for as long as it stays loaded. It takes a few
    /// milliseconds, and the next request allocates the pages again.
    ///
    /// Synced after. On CUDA the pages are freed in stream order, into the
    /// driver's own pool, which hands them back to the system only at the next
    /// synchronization.
    pub fn release_memory(&self) {
        self.device.memory_cleanup();
        if let Err(e) = self.device.sync() {
            warn!("syncing the device after releasing its memory failed: {e:?}");
        }
    }

    /// One-shot transcription. `context` is the user's dictation context,
    /// folded by [`context::fold`]; empty for none.
    ///
    /// # Errors
    ///
    /// Forwards any inference or decode error from [`Self::transcribe_streaming`].
    pub fn transcribe(
        &mut self,
        audio_data: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        context: &str,
        words: bool,
    ) -> Result<Transcript> {
        self.transcribe_streaming(audio_data, sample_rate, language, context, words, |_| {})
    }

    /// Streaming variant — `on_segment` is called with the accumulated
    /// transcription after each window finishes decoding. Returns the final
    /// transcription, with its words when `words` asks for them.
    ///
    /// # Errors
    ///
    /// Returns an error if decoding fails, if the context does not tokenize,
    /// or — for multilingual models — if `language` is not a known whisper
    /// code.
    pub fn transcribe_streaming<F: FnMut(&str)>(
        &mut self,
        audio_data: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        context: &str,
        words: bool,
        mut on_segment: F,
    ) -> Result<Transcript> {
        let started = Instant::now();
        debug!(
            "transcribe: {} samples @ {sample_rate} Hz",
            audio_data.len()
        );
        if sample_rate != SAMPLE_RATE {
            warn!(
                "Whisper expects {SAMPLE_RATE} Hz; got {sample_rate} Hz (daemon should resample)"
            );
        }
        let windows = audio::windows(audio_data, &self.mel_filters, self.config.num_mel_bins);
        let scored = words;
        let previous = self.prompt_tokens(context)?;

        let mut texts: Vec<String> = Vec::new();
        let mut scored_windows: Vec<Vec<Scored>> = Vec::new();
        let mut resolved: Option<String> = None;
        let mut tokens_decoded = 0;
        for w in 0..windows.count {
            self.encode(windows.window(w));
            if w == 0 {
                // The reserved `auto` triggers Whisper's own language
                // detection, once for the whole utterance, on its first
                // window; a `.en` model has no language to choose, so it
                // ignores the request and runs in English.
                resolved = match language {
                    Some("auto") if !self.is_english_only => Some(self.detect_language()?),
                    Some("auto") => None,
                    other => other.map(str::to_string),
                };
            }
            let prompt = self.sequence(&previous, resolved.as_deref())?;
            let (tokens, choices) = self.decode(&prompt, scored)?;
            tokens_decoded += tokens.len();
            let text = self
                .tokenizer
                .decode(&tokens, true)
                .map_err(|e| anyhow!("tokenizer decode: {e}"))?;
            let text = text.trim_start().to_string();
            if scored {
                scored_windows.push(choices);
            }
            if !text.trim().is_empty() {
                texts.push(text);
                on_segment(texts.join(" ").trim());
            }
        }
        let text = texts.join(" ").trim().to_string();
        let words = scored
            .then(|| words::words(&text, &scored_windows, &self.token_bytes))
            .flatten();
        #[allow(clippy::cast_precision_loss)]
        let seconds = audio_data.len() as f32 / SAMPLE_RATE as f32;
        info!(
            "transcribed {seconds:.1} s of audio in {} window(s), {tokens_decoded} tokens, in \
             {:.0} ms{}",
            windows.count,
            started.elapsed().as_secs_f64() * 1000.0,
            if scored { ", scored" } else { "" }
        );
        Ok(Transcript { text, words })
    }

    /// Runs the encoder over one window, `(num_mel_bins, CHUNK_FRAMES)`, and
    /// hands its frames to the decoder's attention.
    fn encode(&mut self, window: &[f32]) {
        let mel = Tensor::<3>::from_data(
            TensorData::new(window.to_vec(), [1, self.config.num_mel_bins, CHUNK_FRAMES]),
            (&self.device, self.dtype),
        );
        let audio = self.model.model.encoder.forward(mel);
        let decoder = &self.model.model.decoder;
        self.steps
            .with_state(|state| decoder.attend_to(&audio, state));
    }

    /// The dictation context as the tokens that follow `<|startofprev|>`.
    ///
    /// Whisper's decoder holds `max_target_positions` tokens, and OpenAI's
    /// decoder gives the previous text at most half of them, less one, so the
    /// transcription keeps the other half: 223 tokens on every Whisper model.
    /// [`context::fit`] keeps the start of a longer context, cut after its
    /// last full sentence, or at a word when no sentence ends in time, and
    /// [`context::close`] ends what is kept as a finished sentence.
    fn prompt_tokens(&self, context: &str) -> Result<Vec<u32>> {
        let max = self.max_context_tokens();
        // Two tokens of the budget are kept spare: one for the period that
        // may close the context, one for the leading space, which can split
        // its first word into one token more.
        let kept = context::close(context::fit(&self.tokenizer, context, max - 2)?);
        if kept.is_empty() {
            return Ok(Vec::new());
        }
        // A prompt carries the leading space a word in running text has, as
        // OpenAI's decoder encodes one.
        let encoding = self
            .tokenizer
            .encode(format!(" {kept}"), false)
            .map_err(|e| anyhow!("tokenizing the dictation context: {e}"))?;
        let mut ids = encoding.get_ids().to_vec();
        ids.truncate(max);
        debug!("prompting with {} tokens of dictation context", ids.len());
        Ok(ids)
    }

    /// The decoder's prompt: the previous text, when there is one, then the
    /// start-of-transcript sequence.
    fn sequence(&self, previous: &[u32], language: Option<&str>) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(previous.len() + 5);
        if !previous.is_empty() {
            tokens.push(self.startofprev_token);
            tokens.extend_from_slice(previous);
        }
        tokens.push(self.sot_token);
        if !self.is_english_only {
            let lang_code = language.unwrap_or("en");
            let lang_id = self
                .tokenizer
                .token_to_id(&format!("<|{lang_code}|>"))
                .ok_or_else(|| anyhow!("unsupported_language"))?;
            tokens.push(lang_id);
            tokens.push(
                self.transcribe_token
                    .expect("multilingual model has transcribe_token"),
            );
        }
        tokens.push(self.no_timestamps_token);
        Ok(tokens)
    }

    /// Detect the spoken language by predicting the `<|lang|>` token from the
    /// window last encoded, restricted to known Whisper language tokens.
    /// Returns the bare ISO code (e.g. `es`). Multilingual models only.
    fn detect_language(&mut self) -> Result<String> {
        let decoder = &self.model.model.decoder;
        let (sot, device) = (self.sot_token, self.device.clone());
        let logits = self
            .steps
            .with_state(|state| decoder.prompt(&[sot], 1, state, &device));
        let scores: Vec<f32> = logits
            .try_into_data()
            .map_err(|e| anyhow!("reading the language logits: {e}"))?
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|e| anyhow!("reading the language logits: {e:?}"))?;
        let best = self
            .language_token_ids
            .iter()
            .copied()
            .filter(|&id| (id as usize) < scores.len())
            .max_by(|&a, &b| scores[a as usize].total_cmp(&scores[b as usize]))
            .ok_or_else(|| anyhow!("language detection produced no token"))?;
        let token = self
            .tokenizer
            .id_to_token(best)
            .ok_or_else(|| anyhow!("detected language token {best} missing from tokenizer"))?;
        let code = token
            .trim_start_matches("<|")
            .trim_end_matches("|>")
            .to_string();
        debug!("Whisper auto-detected language: {code}");
        Ok(code)
    }

    /// Runs `prompt` from position 0 and returns the token it chooses; its
    /// scores row, when `scored`, is kept at the prompt's last position.
    fn prompt(&mut self, prompt: &[u32], scored: bool) -> Result<u32> {
        let padded = self.padded_len(prompt.len());
        let decoder = &self.model.model.decoder;
        let device = self.device.clone();
        let logits = self
            .steps
            .with_state(|state| decoder.prompt(prompt, padded, state, &device));
        let (token, row) = self.steps.chooser().choose(logits, scored);
        if let Some(row) = row {
            self.steps.write_scores(prompt.len() - 1, row);
        }
        finish_read(start_read(token)).map_err(anyhow::Error::msg)
    }

    /// Decodes the window last encoded after `prompt`: the tokens chosen, up
    /// to and with the end of text, and when `scored` what each one's choice
    /// scored.
    fn decode(&mut self, prompt: &[u32], scored: bool) -> Result<(Vec<u32>, Vec<Scored>)> {
        let len = prompt.len();
        let capacity = self.steps.capacity();
        anyhow::ensure!(len < capacity, "a prompt of {len} tokens fills the decoder");
        // The transcription gets half the decoder's context, as OpenAI's
        // decoder gives it, and never more than is left.
        let max_tokens = (self.config.max_target_positions / 2).min(capacity - len);
        let mut tokens = vec![self.prompt(prompt, scored)?];
        // The step already running at the next position, fed the choice the
        // last one left on the device, and the choice it leaves there.
        let mut ahead: Option<Tensor<1, Int>> = None;
        while tokens.len() < max_tokens {
            let last = *tokens.last().expect("the first token");
            if last == self.eot_token {
                break;
            }
            let pos = len + tokens.len() - 1;
            let next = match ahead.take() {
                Some(next) => next,
                None => self.steps.enqueue(pos, Fed::Host(last), scored),
            };
            // Read before the next step is queued: that step writes the same
            // output buffer, and the copy runs in stream order.
            let read = start_read(next.clone());
            // The step after is queued before the host knows what this one
            // chose, so the device never waits on the round trip. It is wasted
            // when the choice ends the transcript.
            if tokens.len() + 1 < max_tokens {
                ahead = Some(self.steps.enqueue(pos + 1, Fed::Device(next), scored));
            }
            tokens.push(finish_read(read).map_err(anyhow::Error::msg)?);
        }
        if !scored {
            return Ok((tokens, Vec::new()));
        }
        let table = self
            .steps
            .read_scores(len - 1, tokens.len())
            .map_err(anyhow::Error::msg)?;
        let mut choices: Vec<Scored> = tokens
            .iter()
            .zip(table.as_chunks::<{ 2 * TOP_K }>().0)
            .map(|(&id, row)| {
                let (probs, ids) = row.split_at(TOP_K);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
                if ids[0] != id {
                    warn!("a scores row is not its token's; its words will not trace");
                }
                Scored {
                    id,
                    prob: probs[0],
                    alternatives: ids[1..]
                        .iter()
                        .zip(&probs[1..])
                        .map(|(&id, &prob)| Guess {
                            id,
                            prob,
                            complete: false,
                        })
                        .collect(),
                }
            })
            .collect();
        self.check_guesses(len, &mut choices)?;
        Ok((tokens, choices))
    }

    /// Marks each guess at `choices` that the decoder shows is a whole word,
    /// so that no alternative sent is the start of a longer one: fed in place
    /// of its choice, at that choice's position, the model's next choice
    /// starts a new word, ends the text, or closes the word with punctuation
    /// ([`words::ends_word`]). One unscored step per guess worth showing
    /// ([`words::worth_checking`]): a likely word start, which a sure word
    /// seldom has.
    ///
    /// Runs on the window just decoded after a prompt of `len` tokens, its
    /// `i`th choice fed at `len + i`. A check writes its guess's keys and
    /// values at its own position, where the step after it only reads them,
    /// so the checks go from the last position back: each reads the window's
    /// own context before it. The next window runs its prompt from position
    /// 0 again.
    fn check_guesses(&mut self, len: usize, choices: &mut [Scored]) -> Result<()> {
        let mut reads = Vec::new();
        for (i, choice) in choices.iter().enumerate().rev() {
            if choice.id == self.eot_token {
                continue;
            }
            for (g, guess) in choice.alternatives.iter().enumerate() {
                if !words::worth_checking(choice.id, guess.id, guess.prob, &self.token_bytes) {
                    continue;
                }
                let next = self.steps.enqueue(len + i, Fed::Host(guess.id), false);
                // Read before the next check is queued: it writes the same
                // output buffer, and the copy runs in stream order.
                reads.push((i, g, start_read(next)));
            }
        }
        let checked = reads.len();
        for (i, g, read) in reads {
            let next = finish_read(read).map_err(anyhow::Error::msg)?;
            choices[i].alternatives[g].complete = words::ends_word(next, &self.token_bytes);
        }
        debug!("checked {checked} guesses for whole words");
        Ok(())
    }
}

struct ModelFiles {
    tokenizer: PathBuf,
    weights: PathBuf,
}

fn resolve_files(dir: &Path) -> Result<ModelFiles> {
    let config = dir.join("config.json");
    anyhow::ensure!(
        config.exists(),
        "config.json not found in {}",
        dir.display()
    );
    let tokenizer = dir.join("tokenizer.json");
    anyhow::ensure!(
        tokenizer.exists(),
        "tokenizer.json not found in {}",
        dir.display()
    );
    let weights = dir.join("model.safetensors");
    anyhow::ensure!(
        weights.exists(),
        "model.safetensors not found in {}",
        dir.display()
    );
    Ok(ModelFiles { tokenizer, weights })
}

/// `.en` is a stable suffix on every OpenAI English-only variant
/// (whisper-tiny.en, base.en, …); the case-sensitive match is deliberate.
#[allow(clippy::case_sensitive_file_extension_comparisons)]
fn is_english_only_model(name: &str) -> bool {
    name.ends_with(".en")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_only_suffix() {
        assert!(is_english_only_model("whisper-tiny.en"));
        assert!(is_english_only_model("whisper-base.en"));
        assert!(is_english_only_model("whisper-medium.en"));
        assert!(!is_english_only_model("whisper-tiny"));
        assert!(!is_english_only_model("whisper-large-v3-turbo"));
        // Case-sensitive: only a lowercase `.en` marks english-only.
        assert!(!is_english_only_model("whisper-tiny.EN"));
    }

    #[test]
    fn words_wanted_reads_the_wire_values() {
        use serde_json::json;
        assert!(words_wanted(Some(&json!(true))));
        assert!(!words_wanted(Some(&json!(false))));
        assert!(!words_wanted(Some(&json!("raw"))));
        assert!(!words_wanted(Some(&json!("calibrated"))));
        assert!(!words_wanted(Some(&json!("alternatives"))));
        assert!(!words_wanted(Some(&json!(1))));
        assert!(!words_wanted(Some(&json!(null))));
        assert!(!words_wanted(None));
    }

    #[test]
    fn resolve_files_requires_all_three() {
        let dir = tempfile::tempdir().unwrap();
        // Nothing present yet → error (names the missing config.json).
        assert!(resolve_files(dir.path()).is_err());
        std::fs::write(dir.path().join("config.json"), "{}").unwrap();
        assert!(resolve_files(dir.path()).is_err()); // tokenizer missing
        std::fs::write(dir.path().join("tokenizer.json"), "{}").unwrap();
        assert!(resolve_files(dir.path()).is_err()); // weights missing
        std::fs::write(dir.path().join("model.safetensors"), b"").unwrap();
        let files = resolve_files(dir.path()).unwrap();
        assert!(files.tokenizer.ends_with("tokenizer.json"));
        assert!(files.weights.ends_with("model.safetensors"));
    }
}
