// SPDX-License-Identifier: GPL-3.0-only
//! Whisper, ported from candle to Burn.
//!
//! - [`audio`]: 16 kHz samples to the log-mel spectrogram, in 30 s windows.
//! - [`model`]: the encoder and the decoder, and the decoder's state.
//! - [`decode`]: greedy decoding, its steps captured as graphs, with the
//!   probabilities a word's confidence is made of.
//! - [`kquant`]: projections kept as Q4_K and Q6_K blocks.
//!
//! # Provenance
//!
//! The model is `candle_transformers::models::whisper` at
//! `jorge-menjivar/candle@eef47d5`, which the candle backend ran, written in
//! the shape of the Voxtral backend's Burn port (`super-voice-voxtral`), whose
//! audio tower is Whisper's encoder.

pub mod audio;
pub mod config;
pub mod decode;
pub mod kquant;
pub mod model;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use burn::nn::{LinearConfig, LinearLayout};
use burn::prelude::*;
use burn::tensor::DType;
use burn_kquant::BlockKind;
use burn_kquant::loader::{Mix, Placement, Role};
use burn_store::{
    ApplyResult, FloatCastAdapter, ModuleAdapter, ModuleContext, ModuleSnapshot, SafetensorsStore,
    StoreTensor, bridge,
};

use crate::whisper::config::WhisperConfig;
use crate::whisper::kquant::Weights;
use crate::whisper::model::{Checkpoint, DECODER_LAYERS, EMBED_TOKENS, ENCODER_LAYERS};

/// The configuration of every linear layer here: the weight keeps the
/// checkpoint's `[d_output, d_input]` layout. A decoding step multiplies one
/// row by every matrix, and that product runs at the memory-bandwidth limit
/// with a column-major weight, several times slower with a row-major one.
pub(crate) fn linear_config(d_input: usize, d_output: usize) -> LinearConfig {
    LinearConfig::new(d_input, d_output).with_layout(LinearLayout::Col)
}

/// Which matrices a load keeps as Q4_K and Q6_K blocks, by part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Precision {
    /// The encoder's projections. They run once a window, on 1,500 rows, so
    /// blocks only save memory there; each window unpacks them again.
    pub encoder: Mix,
    /// The decoder's projections, which every decoding step reads.
    pub decoder: Mix,
    /// The token embedding, which is also the output head.
    pub head: Mix,
}

impl Precision {
    /// Every weight dense.
    pub const DENSE: Self = Self {
        encoder: Mix::Dense,
        decoder: Mix::Dense,
        head: Mix::Dense,
    };

    /// llama.cpp's Q4_K_M for the decoder, Q6_K for the head, the encoder
    /// dense.
    pub const DEFAULT: Self = Self {
        encoder: Mix::Dense,
        decoder: Mix::Q4KM,
        head: Mix::Q6K,
    };

    /// What `WHISPER_WEIGHTS` says: `dense`; nothing, `blocks` or `default`
    /// for the default; a mix for the decoder (`q4km`, `q4km+`, `q4k`,
    /// `q6k`); or parts named `encoder=…,decoder=…,head=…`, the parts left
    /// out keeping the default's.
    ///
    /// # Errors
    ///
    /// What in `spec` is not understood.
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim() {
            "" | "blocks" | "default" => return Ok(Self::DEFAULT),
            "dense" => return Ok(Self::DENSE),
            _ => {}
        }
        let mut precision = Self::DEFAULT;
        for part in spec.split(',') {
            let (name, mix) = part.split_once('=').unwrap_or(("decoder", part));
            let mix = Mix::parse(mix).ok_or_else(|| format!("unknown mix {:?}", mix.trim()))?;
            match name.trim() {
                "encoder" => precision.encoder = mix,
                "decoder" => precision.decoder = mix,
                "head" => precision.head = mix,
                other => return Err(format!("unknown part {other:?}")),
            }
        }
        Ok(precision)
    }

    /// [`Self::parse`] of `WHISPER_WEIGHTS`.
    ///
    /// # Errors
    ///
    /// What in `WHISPER_WEIGHTS` is not understood.
    pub fn from_env() -> Result<Self, String> {
        let spec = std::env::var("WHISPER_WEIGHTS").unwrap_or_default();
        Self::parse(&spec).map_err(|err| format!("WHISPER_WEIGHTS: {err}"))
    }

    /// Whether any matrix is blocks.
    #[must_use]
    pub fn any_blocks(self) -> bool {
        self != Self::DENSE
    }

    /// The precision as the block cache's name and the logs give it.
    #[must_use]
    pub fn tag(self) -> String {
        format!(
            "encoder={},decoder={},head={}",
            self.encoder, self.decoder, self.head
        )
    }

    /// The name of the weights build of a model computing in `dtype`, which
    /// the marker of a finished warm-up carries: the dtype's name when every
    /// weight is dense, and otherwise the decoder's mix, then the encoder's
    /// and the head's where they differ from the default. Only `[a-z0-9-]`.
    #[must_use]
    pub fn weights_id(self, dtype: DType) -> String {
        if !self.any_blocks() {
            return match dtype {
                DType::F16 => "f16",
                DType::BF16 => "bf16",
                _ => "f32",
            }
            .to_string();
        }
        let name = |mix: Mix| mix.name().replace('+', "p");
        let mut id = name(self.decoder);
        if self.encoder != Self::DEFAULT.encoder {
            id.push_str("-enc");
            id.push_str(&name(self.encoder));
        }
        if self.head != Self::DEFAULT.head {
            id.push_str("-head");
            id.push_str(&name(self.head));
        }
        id
    }

    /// The kind the checkpoint's tensor `name` is kept as, of a model of
    /// `encoder_layers` and `decoder_layers` layers: `None` for dense.
    #[must_use]
    pub fn kind(
        self,
        name: &str,
        encoder_layers: usize,
        decoder_layers: usize,
    ) -> Option<BlockKind> {
        if name == EMBED_TOKENS {
            return self.head.kind(Role::Head, 0, 1);
        }
        if let Some((layer, role)) = layer_role(name, ENCODER_LAYERS) {
            return self.encoder.kind(role, layer, encoder_layers);
        }
        let (layer, role) = layer_role(name, DECODER_LAYERS)?;
        self.decoder.kind(role, layer, decoder_layers)
    }

    /// [`Self::kind`] as the loader takes it.
    pub fn placement(self, encoder_layers: usize, decoder_layers: usize) -> Placement {
        Box::new(move |name| self.kind(name, encoder_layers, decoder_layers))
    }
}

/// The layer and role of the checkpoint tensor `name` of the stack whose
/// layers are named `{prefix}{layer}.…`, in Whisper's names: the attentions'
/// `q_proj`, `k_proj`, `v_proj` and `out_proj` (of the self-attention and of
/// the attention over the encoder alike), and the MLP's `fc1`, which places
/// as an up projection, and `fc2`, as a down projection.
fn layer_role(name: &str, prefix: &str) -> Option<(usize, Role)> {
    let rest = name.strip_prefix(prefix)?;
    let (layer, tensor) = rest.split_once('.')?;
    let tensor = tensor.strip_suffix(".weight")?;
    let role = match tensor {
        "fc1" => Role::Up,
        "fc2" => Role::Down,
        _ => {
            let (attention, projection) = tensor.split_once('.')?;
            if attention != "self_attn" && attention != "encoder_attn" {
                return None;
            }
            match projection {
                "q_proj" => Role::Query,
                "k_proj" => Role::Key,
                "v_proj" => Role::Value,
                "out_proj" => Role::AttentionOutput,
                _ => return None,
            }
        }
    };
    Some((layer.parse().ok()?, role))
}

/// Renames the normalization layers' parameters — `weight` and `bias` in
/// PyTorch, `gamma` and `beta` in Burn. The linear weights keep the
/// checkpoint's layout (see [`linear_config`]), so nothing is transposed.
#[derive(Debug, Clone, Default)]
struct CheckpointAdapter;

impl CheckpointAdapter {
    fn is_normalization_layer(module_type: &str) -> bool {
        matches!(module_type, "Struct:LayerNorm")
    }
}

impl ModuleAdapter for CheckpointAdapter {
    fn adapt(&self, mut tensor: StoreTensor, ctx: ModuleContext<'_>) -> StoreTensor {
        let Some(module_type) = ctx.module_type() else {
            return tensor;
        };
        if !Self::is_normalization_layer(module_type) {
            return tensor;
        }
        let name = tensor.name();
        let start = name.rfind('.').map_or(0, |dot| dot + 1);
        let renamed = match &name[start..] {
            "weight" => "gamma",
            "bias" => "beta",
            _ => return tensor,
        };
        let renamed = format!("{}{renamed}", &name[..start]);
        tensor.set_name(renamed);
        tensor
    }

    fn get_alternative_param_name(&self, param_name: &str, module_type: &str) -> Option<String> {
        if !Self::is_normalization_layer(module_type) {
            return None;
        }
        match param_name {
            "gamma" => Some("weight".to_string()),
            "beta" => Some("bias".to_string()),
            _ => None,
        }
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Counts the checkpoint's bytes into `read` as each tensor's are drawn, which
/// is how far a load has got. First in the chain, so it counts what the file
/// holds rather than what a cast turns it into.
///
/// Adapted from the Qwen ASR backend's adapter of the same name.
#[derive(Debug, Clone)]
struct ReadCounter(Arc<AtomicU64>);

impl ModuleAdapter for ReadCounter {
    fn adapt(&self, tensor: StoreTensor, _ctx: ModuleContext<'_>) -> StoreTensor {
        let read = Arc::clone(&self.0);
        let bytes = tensor.byte_len() as u64;
        let (name, dtype, shape) = (
            tensor.name().to_string(),
            tensor.dtype(),
            tensor.shape().into(),
        );
        bridge::map_data(tensor, name, dtype, shape, move |data| {
            read.fetch_add(bytes, Ordering::Relaxed);
            data
        })
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

/// Fills `model`, freshly built, from the checkpoint `weights`, casting every
/// weight to `dtype` and counting the bytes it reads into `read`. `blocks` are
/// the checkpoint's tensors the model already holds as blocks, which no
/// parameter claims.
fn fill(
    mut model: Checkpoint,
    weights: &Path,
    dtype: DType,
    read: &Arc<AtomicU64>,
    blocks: &[String],
) -> Result<Checkpoint, String> {
    let mut store = SafetensorsStore::from_file(weights)
        .with_from_adapter(
            ReadCounter(Arc::clone(read))
                .chain(CheckpointAdapter)
                .chain(FloatCastAdapter::to(dtype)),
        )
        .allow_partial(true);
    let mut result: ApplyResult = model
        .load_from(&mut store)
        .map_err(|err| format!("loading {}: {err}", weights.display()))?;
    result.unused.retain(|name| !blocks.contains(name));
    result
        .missing
        .retain(|(path, _)| !path.ends_with(".blocks"));
    if !result.errors.is_empty() {
        let errors: Vec<String> = result.errors.iter().map(ToString::to_string).collect();
        return Err(errors.join(", "));
    }
    if !result.missing.is_empty() {
        let missing: Vec<&str> = result.missing.iter().map(|(p, _)| p.as_str()).collect();
        return Err(format!(
            "{} parameters are not in the checkpoint, e.g. {:?}",
            missing.len(),
            &missing[..missing.len().min(5)]
        ));
    }
    // Tensors no parameter claims: a checkpoint carrying weights this port
    // never reads is one it does not implement. `proj_out`, which some
    // conversions write, is the token embedding again.
    result.unused.retain(|name| !name.starts_with("proj_out."));
    if !result.unused.is_empty() {
        return Err(format!(
            "{} tensors of the checkpoint belong to no parameter, e.g. {:?}",
            result.unused.len(),
            &result.unused[..result.unused.len().min(5)]
        ));
    }
    Ok(model)
}

/// Builds the model `cfg` describes from the checkpoint `weights`, its
/// matrices kept as `precision` places them, in `dtype`. The blocks come from,
/// or go to, a cache in `cache_dir` when there is one. The checkpoint's bytes
/// are counted into `read` as they are read, or found in that cache.
///
/// # Errors
///
/// If a file cannot be read, a tensor is missing, unused or of the wrong
/// shape, or the blocks cannot be made.
pub fn load(
    cfg: &WhisperConfig,
    weights: &Path,
    precision: Precision,
    dtype: DType,
    cache_dir: Option<&Path>,
    device: &Device,
    read: &Arc<AtomicU64>,
) -> Result<Checkpoint, String> {
    if !precision.any_blocks() {
        return fill(
            Checkpoint::init(cfg, Weights::Dense, device),
            weights,
            dtype,
            read,
            &[],
        );
    }
    let files = [weights.to_path_buf()];
    let checkpoint = burn_kquant::loader::Checkpoint::open(&files)
        .map_err(|err| format!("reading the checkpoint: {err}"))?;
    let mut quantizer = burn_kquant::loader::Quantizer::new(
        checkpoint,
        precision.placement(cfg.encoder_layers, cfg.decoder_layers),
    )
    .with_read_counter(Arc::clone(read));
    if let Some(path) = cache_dir
        .and_then(|dir| burn_kquant::loader::BlockCache::path(dir, &files, &precision.tag()))
    {
        let cache = burn_kquant::loader::BlockCache::open(path);
        log::info!(
            "{} the blocks ({}) {} {}",
            if cache.is_whole() {
                "reading"
            } else {
                "making"
            },
            precision.tag(),
            if cache.is_whole() { "from" } else { "into" },
            cache.file_path().display()
        );
        quantizer = quantizer.with_cache(cache);
    }
    let model = Checkpoint::init(cfg, Weights::Blocks(&quantizer), device);
    if let Some(error) = quantizer.error() {
        return Err(format!("quantizing the weights: {error}"));
    }
    let model = fill(model, weights, dtype, read, &quantizer.taken())?;
    quantizer.finish();
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_q4_k_m_for_the_decoder_with_a_q6_k_head() {
        let p = Precision::DEFAULT;
        let kind = |name: &str| p.kind(name, 32, 4);
        assert_eq!(kind(EMBED_TOKENS), Some(BlockKind::Q6K));
        assert_eq!(
            kind("model.decoder.layers.0.self_attn.q_proj.weight"),
            Some(BlockKind::Q4K)
        );
        assert_eq!(
            kind("model.decoder.layers.1.encoder_attn.out_proj.weight"),
            Some(BlockKind::Q4K)
        );
        // Four layers: llama.cpp gives the value and down projections of
        // layers 2 and 3 more bits.
        assert_eq!(
            kind("model.decoder.layers.0.fc2.weight"),
            Some(BlockKind::Q4K)
        );
        assert_eq!(
            kind("model.decoder.layers.3.fc2.weight"),
            Some(BlockKind::Q6K)
        );
        assert_eq!(
            kind("model.decoder.layers.2.self_attn.v_proj.weight"),
            Some(BlockKind::Q6K)
        );
        assert_eq!(kind("model.decoder.layers.0.fc1.bias"), None);
        assert_eq!(kind("model.decoder.layers.0.final_layer_norm.weight"), None);
        assert_eq!(kind("model.encoder.layers.0.fc1.weight"), None);
        assert_eq!(kind("model.decoder.embed_positions.weight"), None);
        assert_eq!(Precision::DENSE.kind(EMBED_TOKENS, 32, 4), None);
    }

    #[test]
    fn a_precision_is_parsed_from_its_parts() {
        assert_eq!(Precision::parse("dense"), Ok(Precision::DENSE));
        assert_eq!(Precision::parse(""), Ok(Precision::DEFAULT));
        assert_eq!(
            Precision::parse("encoder=q4km"),
            Ok(Precision {
                encoder: Mix::Q4KM,
                ..Precision::DEFAULT
            })
        );
        assert_eq!(
            Precision::parse("q6k, head=dense"),
            Ok(Precision {
                encoder: Mix::Dense,
                decoder: Mix::Q6K,
                head: Mix::Dense,
            })
        );
        assert!(Precision::parse("decoder=q3k").is_err());
        assert!(Precision::parse("projector=q4k").is_err());
    }

    #[test]
    fn the_weights_id_names_the_build() {
        assert_eq!(Precision::DENSE.weights_id(DType::F16), "f16");
        assert_eq!(Precision::DENSE.weights_id(DType::F32), "f32");
        assert_eq!(Precision::DEFAULT.weights_id(DType::F16), "q4km");
        assert_eq!(
            Precision::parse("encoder=q4km")
                .unwrap()
                .weights_id(DType::F16),
            "q4km-encq4km"
        );
        assert_eq!(
            Precision::parse("q4km+").unwrap().weights_id(DType::F16),
            "q4kmp"
        );
    }
}
