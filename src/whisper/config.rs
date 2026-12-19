// SPDX-License-Identifier: GPL-3.0-only
//! The model's `config.json`, as Hugging Face's Whisper checkpoints write it.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

/// The parts of `config.json` the model is built from.
#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub decoder_ffn_dim: usize,
    pub num_mel_bins: usize,
    /// Encoder frames: half the spectrogram frames of a 30 s window.
    pub max_source_positions: usize,
    /// The decoder's context, prompt and transcript together.
    pub max_target_positions: usize,
    pub vocab_size: usize,
    /// Tokens the decoder never chooses. The older checkpoints carry them in
    /// `config.json`; newer ones, large-v3-turbo among them, only in
    /// `generation_config.json`, which [`WhisperConfig::read`] falls back to.
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
}

/// The part of `generation_config.json` read when `config.json` has no
/// `suppress_tokens`.
#[derive(Deserialize)]
struct GenerationConfig {
    #[serde(default)]
    suppress_tokens: Vec<u32>,
}

impl WhisperConfig {
    /// Read `config.json` in `dir`, and the suppressed tokens from
    /// `generation_config.json` beside it when `config.json` has none.
    ///
    /// # Errors
    ///
    /// If `config.json` is missing or either file is not a Whisper config.
    pub fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let json =
            std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let mut config: Self = serde_json::from_str(&json).context("parse config.json")?;
        if config.suppress_tokens.is_empty() {
            let path = dir.join("generation_config.json");
            if let Ok(json) = std::fs::read_to_string(&path) {
                let generation: GenerationConfig =
                    serde_json::from_str(&json).context("parse generation_config.json")?;
                config.suppress_tokens = generation.suppress_tokens;
            }
        }
        anyhow::ensure!(
            config
                .d_model
                .is_multiple_of(config.encoder_attention_heads)
                && config
                    .d_model
                    .is_multiple_of(config.decoder_attention_heads),
            "d_model {} is not a whole number of heads",
            config.d_model
        );
        Ok(config)
    }

    /// The same model with at most `layers` encoder and decoder layers, for a
    /// warm-up that only compiles kernels.
    #[must_use]
    pub fn truncated(mut self, layers: usize) -> Self {
        self.encoder_layers = self.encoder_layers.min(layers);
        self.decoder_layers = self.decoder_layers.min(layers);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppressed_tokens_come_from_the_generation_config_when_the_config_has_none() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"d_model":1280,"encoder_layers":32,"encoder_attention_heads":20,
               "encoder_ffn_dim":5120,"decoder_layers":4,"decoder_attention_heads":20,
               "decoder_ffn_dim":5120,"num_mel_bins":128,"max_source_positions":1500,
               "max_target_positions":448,"vocab_size":51866}"#,
        )
        .unwrap();
        let config = WhisperConfig::read(dir.path()).unwrap();
        assert_eq!(config.suppress_tokens, Vec::<u32>::new());
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"suppress_tokens":[1,2,7]}"#,
        )
        .unwrap();
        let config = WhisperConfig::read(dir.path()).unwrap();
        assert_eq!(config.suppress_tokens, [1, 2, 7]);
        assert_eq!(config.truncated(2).encoder_layers, 2);
    }
}
