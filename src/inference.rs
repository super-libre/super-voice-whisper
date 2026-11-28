// SPDX-License-Identifier: GPL-3.0-only
//! Self-contained Whisper inference on candle + tokenizers. No Super Voice deps.
//!
//! Ported from `reference/in-tree-models/local/whisper/model.rs` with the
//! Super STT wrappers stripped. Two correctness fixes vs. the reference:
//!
//! 1. The decoder prompt is built by model capability — `.en` variants emit
//!    `[sot, no_timestamps]` (no language or task token), matching OpenAI's
//!    reference decoder. The original code unconditionally pushed
//!    `<|transcribe|>`, which produced empty/garbage output for `.en` models.
//! 2. The temperature-fallback no longer rejects results shorter than 6
//!    characters; any non-empty decode is accepted.
//!
//! The user's dictation context, when there is one, is the decoder's previous
//! text: `<|startofprev|>` and its tokens ahead of the start-of-transcript
//! sequence, as OpenAI's decoder places an `initial_prompt`. Only the tokens
//! decoded after that sequence are the transcription.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use candle_core::utils::{cuda_is_available, metal_is_available};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::{VarBuilder, ops::softmax};
use candle_transformers::models::whisper::{self as m, Config, audio};
use log::{debug, info, warn};
use tokenizers::Tokenizer;

use crate::context;

const SAMPLE_RATE: u32 = 16000;
/// The token that opens the previous text a decode is conditioned on.
const STARTOFPREV_TOKEN: &str = "<|startofprev|>";
const MEL_FILTERS_80: &[u8] = include_bytes!("data/melfilters.bytes");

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

pub struct WhisperEngine {
    model: m::model::Whisper,
    tokenizer: Tokenizer,
    device: Device,
    config: Config,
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

impl WhisperEngine {
    /// Load a Whisper model from a directory containing `config.json`,
    /// `tokenizer.json`, and `model.safetensors`. `model_name` is the wire name
    /// from the load request (e.g. `whisper-tiny.en`); a `.en` suffix marks
    /// the variant as English-only. We can't read this from the HF tokenizer:
    /// `openai/whisper-*.en` keeps the `<|en|>` token in `tokenizer.json` even
    /// though the model was trained never to emit it.
    ///
    /// # Errors
    ///
    /// Returns an error if the model directory is missing expected files, the
    /// requested device cannot be initialized, the config/tokenizer can't be
    /// parsed, or weights fail to load.
    pub fn load(model_dir: &Path, model_name: &str, force_cpu: bool) -> Result<Self> {
        let files = resolve_files(model_dir)?;
        let is_english_only = is_english_only_model(model_name);

        let device = select_device(force_cpu)?;

        let config_str = std::fs::read_to_string(&files.config)
            .with_context(|| format!("read {}", files.config.display()))?;
        let config: Config = serde_json::from_str(&config_str).context("parse config.json")?;

        let tokenizer = Tokenizer::from_file(&files.tokenizer)
            .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;

        // Only 80-bin filters are bundled; 128 is large-v3 territory and out of
        // scope for this backend.
        let mel_bytes = match config.num_mel_bins {
            80 => MEL_FILTERS_80,
            n => anyhow::bail!("unsupported num_mel_bins {n}; this backend bundles 80 only"),
        };
        let mut mel_filters = vec![0f32; mel_bytes.len() / 4];
        Cursor::new(mel_bytes).read_f32_into::<LittleEndian>(&mut mel_filters)?;

        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&files.weights], m::DTYPE, &device)
                .context("load model weights")?
        };
        let model = m::model::Whisper::load(&vb, config.clone()).context("build Whisper model")?;

        let sot_token = tokenizer
            .token_to_id(m::SOT_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("missing sot token"))?;
        let eot_token = tokenizer
            .token_to_id(m::EOT_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("missing eot token"))?;
        let no_timestamps_token = tokenizer
            .token_to_id(m::NO_TIMESTAMPS_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("missing no_timestamps token"))?;
        let startofprev_token = tokenizer
            .token_to_id(STARTOFPREV_TOKEN)
            .ok_or_else(|| anyhow::anyhow!("missing startofprev token"))?;

        let transcribe_token = if is_english_only {
            None
        } else {
            Some(
                tokenizer
                    .token_to_id(m::TRANSCRIBE_TOKEN)
                    .ok_or_else(|| anyhow::anyhow!("missing transcribe token"))?,
            )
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

        info!("Whisper model loaded on {device:?} (english_only={is_english_only})");
        Ok(Self {
            model,
            tokenizer,
            device,
            config,
            mel_filters,
            sot_token,
            startofprev_token,
            transcribe_token,
            eot_token,
            no_timestamps_token,
            is_english_only,
            language_token_ids,
        })
    }

    pub fn device_label(&self) -> &'static str {
        match &self.device {
            Device::Cpu => "cpu",
            Device::Cuda(_) => "cuda",
            Device::Metal(_) => "metal",
        }
    }

    pub fn is_english_only(&self) -> bool {
        self.is_english_only
    }

    /// One-shot transcription. Runs segmented decoding and returns the joined
    /// transcription. `context` is the user's dictation context, folded by
    /// [`context::fold`]; empty for none.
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
    ) -> Result<String> {
        self.transcribe_streaming(audio_data, sample_rate, language, context, |_| {})
    }

    /// Streaming variant — `on_segment` is called with the accumulated
    /// transcription after each 30 s segment finishes decoding. Returns the
    /// final transcription.
    ///
    /// # Errors
    ///
    /// Returns an error if mel extraction or decoding fails, if the context
    /// does not tokenize, or — for multilingual models — if `language` is not
    /// a known whisper code.
    pub fn transcribe_streaming<F: FnMut(&str)>(
        &mut self,
        audio_data: &[f32],
        sample_rate: u32,
        language: Option<&str>,
        context: &str,
        mut on_segment: F,
    ) -> Result<String> {
        debug!(
            "transcribe: {} samples @ {sample_rate} Hz",
            audio_data.len()
        );

        if sample_rate != SAMPLE_RATE {
            warn!(
                "Whisper expects {SAMPLE_RATE} Hz; got {sample_rate} Hz (daemon should resample)"
            );
        }

        let mel = audio::pcm_to_mel(&self.config, audio_data, &self.mel_filters);
        let mel_len = mel.len();
        let mel = Tensor::from_vec(
            mel,
            (
                1,
                self.config.num_mel_bins,
                mel_len / self.config.num_mel_bins,
            ),
            &self.device,
        )
        .context("build mel tensor")?;

        // The reserved `auto` triggers Whisper's own language detection, once
        // for the whole utterance; a `.en` model has no language to choose, so
        // it ignores the request and runs in English.
        let resolved = match language {
            Some("auto") if !self.is_english_only => Some(self.detect_language(&mel)?),
            Some("auto") => None,
            other => other.map(str::to_string),
        };
        let prompt = self.prompt_tokens(context)?;
        self.run_segmented(&mel, resolved.as_deref(), &prompt, &mut on_segment)
    }

    /// The dictation context as the tokens that follow `<|startofprev|>`.
    ///
    /// Whisper's decoder holds `max_target_positions` tokens, and OpenAI's
    /// decoder gives the previous text at most half of them, less one, so the
    /// transcription keeps the other half: 223 tokens on every Whisper model.
    /// [`context::fit`] keeps the start of a longer context, cut at a word.
    fn prompt_tokens(&self, context: &str) -> Result<Vec<u32>> {
        if context.trim().is_empty() {
            return Ok(Vec::new());
        }
        let max = self.config.max_target_positions / 2 - 1;
        let kept = context::fit(&self.tokenizer, context, max)?;
        // A prompt carries the leading space a word in running text has, as
        // OpenAI's decoder encodes one.
        let encoding = self
            .tokenizer
            .encode(format!(" {kept}"), false)
            .map_err(|e| anyhow::anyhow!("tokenizing the dictation context: {e}"))?;
        let mut ids = encoding.get_ids().to_vec();
        ids.truncate(max);
        debug!("prompting with {} tokens of dictation context", ids.len());
        Ok(ids)
    }

    fn run_segmented<F: FnMut(&str)>(
        &mut self,
        mel: &Tensor,
        language: Option<&str>,
        prompt: &[u32],
        on_segment: &mut F,
    ) -> Result<String> {
        let (_, _, content_frames) = mel.dims3()?;
        let mut seek = 0;
        let mut segments: Vec<String> = Vec::new();
        let n_frames = 3000;

        while seek < content_frames {
            let segment_size = usize::min(content_frames - seek, n_frames);
            let mel_segment = mel.narrow(2, seek, segment_size)?;

            let segment_text = self.decode_with_fallback(&mel_segment, language, prompt)?;
            if !segment_text.trim().is_empty() {
                segments.push(segment_text);
                let joined = segments.join(" ").trim().to_string();
                on_segment(&joined);
            }
            seek += segment_size;
        }

        Ok(segments.join(" ").trim().to_string())
    }

    fn decode_with_fallback(
        &mut self,
        mel_segment: &Tensor,
        language: Option<&str>,
        prompt: &[u32],
    ) -> Result<String> {
        let temperatures = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
        let mut last_err: Option<anyhow::Error> = None;

        for &t in &temperatures {
            match self.decode_simple(mel_segment, t, language, prompt) {
                Ok(result) if !result.trim().is_empty() => return Ok(result),
                Ok(_) => {}
                Err(e) => last_err = Some(e),
            }
        }

        if let Some(err) = last_err {
            Err(err)
        } else {
            Ok(String::new())
        }
    }

    /// Detect the spoken language by predicting the `<|lang|>` token from the
    /// first ≤30 s of audio, restricted to known Whisper language tokens.
    /// Returns the bare ISO code (e.g. `es`). Multilingual models only.
    fn detect_language(&mut self, mel: &Tensor) -> Result<String> {
        let (_, _, frames) = mel.dims3()?;
        let seg = mel.narrow(2, 0, frames.min(3000))?;
        let audio_features = self.model.encoder.forward(&seg, true)?;
        let sot = Tensor::new(&[self.sot_token], &self.device)?.unsqueeze(0)?;
        let ys = self.model.decoder.forward(&sot, &audio_features, true)?;
        let (_, seq_len, _) = ys.dims3()?;
        let logits = self
            .model
            .decoder
            .final_linear(&ys.i((..1, seq_len - 1..))?)?
            .i(0)?
            .i(0)?;
        // Mask everything except the `<|lang|>` candidates, then take the argmax.
        let mut mask = vec![f32::NEG_INFINITY; self.config.vocab_size];
        for &id in &self.language_token_ids {
            if let Some(slot) = mask.get_mut(id as usize) {
                *slot = 0.0;
            }
        }
        let masked = logits.broadcast_add(&Tensor::new(mask.as_slice(), &self.device)?)?;
        let scores: Vec<f32> = masked.to_vec1()?;
        let best = scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| u32::try_from(i).unwrap())
            .ok_or_else(|| anyhow::anyhow!("language detection produced no token"))?;
        let token = self.tokenizer.id_to_token(best).ok_or_else(|| {
            anyhow::anyhow!("detected language token {best} missing from tokenizer")
        })?;
        let code = token
            .trim_start_matches("<|")
            .trim_end_matches("|>")
            .to_string();
        debug!("Whisper auto-detected language: {code}");
        Ok(code)
    }

    /// Decode one segment. A non-empty `prompt` goes ahead of the
    /// start-of-transcript sequence as the previous text, and is not part of
    /// what is returned.
    fn decode_simple(
        &mut self,
        mel: &Tensor,
        temperature: f64,
        language: Option<&str>,
        prompt: &[u32],
    ) -> Result<String> {
        let audio_features = self.model.encoder.forward(mel, true)?;

        let suppress_tokens: Vec<f32> = (0..u32::try_from(self.config.vocab_size).unwrap())
            .map(|i| {
                if self.config.suppress_tokens.contains(&i) {
                    f32::NEG_INFINITY
                } else {
                    0f32
                }
            })
            .collect();
        let suppress_tokens_tensor = Tensor::new(suppress_tokens.as_slice(), &self.device)?;

        let sample_len = self.config.max_target_positions / 2;
        let mut tokens = Vec::with_capacity(prompt.len() + 5 + sample_len);
        if !prompt.is_empty() {
            tokens.push(self.startofprev_token);
            tokens.extend_from_slice(prompt);
        }
        tokens.push(self.sot_token);

        if !self.is_english_only {
            let lang_code = language.unwrap_or("en");
            let lang_tok = format!("<|{lang_code}|>");
            let lang_id = self
                .tokenizer
                .token_to_id(&lang_tok)
                .ok_or_else(|| anyhow::anyhow!("unsupported_language"))?;
            tokens.push(lang_id);
            tokens.push(
                self.transcribe_token
                    .expect("multilingual model has transcribe_token"),
            );
        }
        tokens.push(self.no_timestamps_token);
        let transcript_start = tokens.len();

        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), mel.device())?.unsqueeze(0)?;
            let ys = self
                .model
                .decoder
                .forward(&tokens_t, &audio_features, i == 0)?;

            let (_, seq_len, _) = ys.dims3()?;
            let logits = self
                .model
                .decoder
                .final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;
            let logits = logits.broadcast_add(&suppress_tokens_tensor)?;

            let next_token = if temperature > 0f64 {
                let prs = softmax(&(&logits / temperature)?, 0)?;
                let v: Vec<f32> = prs.to_vec1()?;
                v.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| u32::try_from(i).unwrap())
                    .unwrap()
            } else {
                let v: Vec<f32> = logits.to_vec1()?;
                v.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| u32::try_from(i).unwrap())
                    .unwrap()
            };

            tokens.push(next_token);
            if next_token == self.eot_token || tokens.len() > self.config.max_target_positions {
                break;
            }
        }

        let text = self
            .tokenizer
            .decode(&tokens[transcript_start..], true)
            .map_err(|e| anyhow::anyhow!("tokenizer decode: {e}"))?;
        Ok(text.trim_start().to_string())
    }
}

struct ModelFiles {
    config: PathBuf,
    tokenizer: PathBuf,
    weights: PathBuf,
}

/// Picks the device a model loads on: CUDA when this is a CUDA build and a GPU
/// is present, Metal when this is a Metal build, and the CPU otherwise or when
/// the load asked for it. A Mac without a usable Metal device (a VM, say)
/// falls back to the CPU rather than failing the load.
fn select_device(force_cpu: bool) -> Result<Device> {
    if force_cpu {
        info!("Whisper: using CPU (forced)");
        return Ok(Device::Cpu);
    }
    if cuda_is_available() {
        info!("Whisper: using CUDA device");
        return Device::new_cuda(0).context("Failed to create CUDA device");
    }
    if metal_is_available() {
        match Device::new_metal(0) {
            Ok(device) => {
                info!("Whisper: using Metal device");
                return Ok(device);
            }
            Err(e) => warn!("Whisper: Metal device unavailable ({e}); using CPU"),
        }
    } else {
        info!("Whisper: using CPU (no GPU available)");
    }
    Ok(Device::Cpu)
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
    Ok(ModelFiles {
        config,
        tokenizer,
        weights,
    })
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
        assert!(!is_english_only_model("whisper-large"));
        // Case-sensitive: only a lowercase `.en` marks english-only.
        assert!(!is_english_only_model("whisper-tiny.EN"));
    }

    #[test]
    fn mel_filters_blob_is_well_formed() {
        // 80-bin filters: 80 × 201 = 16080 f32 = 64320 bytes. A truncated or
        // mis-vendored blob (wrong length / not 4-byte aligned) fails here in CI
        // rather than at GPU load time.
        assert_eq!(MEL_FILTERS_80.len() % 4, 0, "blob must be 4-byte aligned");
        assert_eq!(MEL_FILTERS_80.len(), 64320);
        let count = MEL_FILTERS_80.len() / 4;
        assert_eq!(count, 16080);
        assert_eq!(count % 80, 0, "must be a whole number of 80-bin filters");
        // Decodes cleanly as little-endian f32.
        let mut filters = vec![0f32; count];
        Cursor::new(MEL_FILTERS_80)
            .read_f32_into::<LittleEndian>(&mut filters)
            .unwrap();
        assert_eq!(filters.len(), 16080);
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
        assert!(files.config.ends_with("config.json"));
        assert!(files.tokenizer.ends_with("tokenizer.json"));
        assert!(files.weights.ends_with("model.safetensors"));
    }
}
