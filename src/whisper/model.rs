// SPDX-License-Identifier: GPL-3.0-only
//! Whisper's encoder and decoder.
//!
//! - The encoder: two convolutions over the spectrogram of a 30 s window, the
//!   second halving it to `max_source_positions` frames, learnt positions,
//!   and pre-norm transformer layers over the whole window. It runs once a
//!   window, like a prefill.
//! - The decoder: learnt positions, pre-norm layers of causal self-attention,
//!   attention over the encoder's frames and a GELU MLP, and an output head
//!   that is the token embedding's transpose.
//!
//! Everything that changes while decoding lives in [`DecoderState`]: the
//! self-attention's keys and values, preallocated to the decoder's whole
//! context, and the keys and values of every layer's attention over the
//! encoder's frames, computed once a window. A decoding step reads the state
//! and writes nothing, so that it can be captured as a graph (see
//! [`super::decode`]): its own keys and values come back with its output, for
//! the caller to store.
//!
//! The parameters' names are the checkpoint's: the store fills them without a
//! remapping.

// `slice_assign` takes one range per dimension, in an array.
#![allow(clippy::single_range_in_vec_init)]

use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, PaddingConfig1d};
use burn::prelude::*;
use burn::tensor::activation::gelu;
use burn::tensor::module::{AttentionCache, attention};
use burn::tensor::ops::{AttentionModuleOptions, CausalAlignment};
use burn::tensor::{DType, IndexingUpdateOp};

use crate::whisper::config::WhisperConfig;
use crate::whisper::kquant::{QLinear, TiedEmbedding, Weights};
use crate::whisper::linear_config;

/// Whisper's layer norms, at PyTorch's default epsilon.
const LAYER_NORM_EPS: f64 = 1e-5;

/// `torch.finfo(torch.float16).max - 1000`, where the encoder clamps in f16.
const F16_CLAMP: f64 = 64_504.0;

/// The checkpoint's name of the token embedding, which is also the head.
pub const EMBED_TOKENS: &str = "model.decoder.embed_tokens.weight";
/// The prefix of the encoder's layers' names.
pub const ENCODER_LAYERS: &str = "model.encoder.layers.";
/// The prefix of the decoder's layers' names.
pub const DECODER_LAYERS: &str = "model.decoder.layers.";

/// Attention options: causal ones aligned on the bottom right corner, the
/// default `1/sqrt(head_dim)` scale either way, which is the `head_dim^-1/4`
/// Whisper applies to the queries and to the keys.
fn options(causal: bool) -> AttentionModuleOptions {
    AttentionModuleOptions {
        scale: None,
        softcap: None,
        is_causal: causal,
        causal_alignment: CausalAlignment::BottomRight,
        sliding_window: None,
    }
}

fn layer_norm(d: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(d)
        .with_epsilon(LAYER_NORM_EPS)
        .init(device)
}

#[derive(Module, Debug)]
struct Attention {
    q_proj: QLinear,
    /// Whisper's key projection alone has no bias.
    k_proj: QLinear,
    v_proj: QLinear,
    out_proj: QLinear,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    /// The attention whose tensors are named `{prefix}.q_proj.weight` and so
    /// on.
    fn init(d: usize, heads: usize, prefix: &str, weights: Weights<'_>, device: &Device) -> Self {
        let linear = |name: &str, bias: bool| {
            QLinear::init(
                &linear_config(d, d).with_bias(bias),
                &format!("{prefix}.{name}.weight"),
                weights,
                device,
            )
        };
        Self {
            q_proj: linear("q_proj", true),
            k_proj: linear("k_proj", false),
            v_proj: linear("v_proj", true),
            out_proj: linear("out_proj", true),
            heads,
            head_dim: d / heads,
        }
    }

    /// `(B, L, H · D)` to `(B, H, L, D)`.
    fn split(&self, xs: Tensor<3>) -> Tensor<4> {
        let [b, l, _] = xs.dims();
        xs.reshape([b, l, self.heads, self.head_dim])
            .swap_dims(1, 2)
    }

    /// `(B, H, L, D)` through the output projection to `(B, L, H · D)`.
    fn merge(&self, xs: Tensor<4>) -> Tensor<3> {
        let [b, h, l, d] = xs.dims();
        self.out_proj
            .forward(xs.swap_dims(1, 2).reshape([b, l, h * d]))
    }

    /// The keys and values of `xs` `(B, L, d)`, `(B, H, L, D)` each.
    fn keys_values(&self, xs: Tensor<3>) -> (Tensor<4>, Tensor<4>) {
        (
            self.split(self.k_proj.forward(xs.clone())),
            self.split(self.v_proj.forward(xs)),
        )
    }

    /// Every position of `xs` over every other: the encoder's attention.
    fn forward_full(&self, xs: Tensor<3>) -> Tensor<3> {
        let q = self.split(self.q_proj.forward(xs.clone()));
        let (k, v) = self.keys_values(xs);
        self.merge(attention(q, k, v, None, None, None, options(false)))
    }

    /// The queries of `xs` over keys and values computed already: the
    /// decoder's attention over the encoder's frames.
    fn forward_over(&self, xs: Tensor<3>, k: Tensor<4>, v: Tensor<4>) -> Tensor<3> {
        let q = self.split(self.q_proj.forward(xs));
        self.merge(attention(q, k, v, None, None, None, options(false)))
    }

    /// Causal self-attention of a prompt `xs` `(1, L, d)` at positions
    /// `0..L`, returning its keys and values `(1, H, L, D)` for the cache.
    fn forward_prompt(&self, xs: Tensor<3>) -> (Tensor<3>, Tensor<4>, Tensor<4>) {
        let q = self.split(self.q_proj.forward(xs.clone()));
        let (k, v) = self.keys_values(xs);
        let out = attention(q, k.clone(), v.clone(), None, None, None, options(true));
        (self.merge(out), k, v)
    }

    /// Self-attention of one token `xs` `(1, 1, d)` over the first
    /// `step.position` positions of `cached_k` and `cached_v` and itself.
    /// Returns its keys and values, `(2, H, 1, D)`, for the caller to store.
    fn forward_step(
        &self,
        xs: Tensor<3>,
        cached_k: Tensor<4>,
        cached_v: Tensor<4>,
        step: &Step,
    ) -> (Tensor<3>, Tensor<4>) {
        let q = self.split(self.q_proj.forward(xs.clone()));
        let (k, v) = self.keys_values(xs);
        let cache = AttentionCache::new(step.position.clone(), step.depth)
            .with_appended(k.clone(), v.clone());
        let out = attention(
            q,
            cached_k,
            cached_v,
            None,
            None,
            Some(cache),
            options(true),
        );
        (self.merge(out), Tensor::cat(vec![k, v], 0))
    }
}

#[derive(Module, Debug)]
struct EncoderLayer {
    self_attn: Attention,
    self_attn_layer_norm: LayerNorm,
    fc1: QLinear,
    fc2: QLinear,
    final_layer_norm: LayerNorm,
}

impl EncoderLayer {
    fn init(cfg: &WhisperConfig, layer: usize, weights: Weights<'_>, device: &Device) -> Self {
        let (d, ffn) = (cfg.d_model, cfg.encoder_ffn_dim);
        let name = |tensor: &str| format!("{ENCODER_LAYERS}{layer}.{tensor}.weight");
        Self {
            self_attn: Attention::init(
                d,
                cfg.encoder_attention_heads,
                &format!("{ENCODER_LAYERS}{layer}.self_attn"),
                weights,
                device,
            ),
            self_attn_layer_norm: layer_norm(d, device),
            fc1: QLinear::init(&linear_config(d, ffn), &name("fc1"), weights, device),
            fc2: QLinear::init(&linear_config(ffn, d), &name("fc2"), weights, device),
            final_layer_norm: layer_norm(d, device),
        }
    }

    fn forward(&self, xs: Tensor<3>) -> Tensor<3> {
        let xs = xs.clone()
            + self
                .self_attn
                .forward_full(self.self_attn_layer_norm.forward(xs));
        let hidden = self.final_layer_norm.forward(xs.clone());
        let xs = xs + self.fc2.forward(gelu(self.fc1.forward(hidden)));
        // Whisper's guard against f16 overflow, which candle and the Hugging
        // Face implementation both apply: an activation past f16's range would
        // become an infinity and poison every layer after it.
        if xs.dtype() == DType::F16 {
            xs.clamp(-F16_CLAMP, F16_CLAMP)
        } else {
            xs
        }
    }
}

#[derive(Module, Debug)]
pub struct Encoder {
    conv1: Conv1d,
    conv2: Conv1d,
    /// `(max_source_positions, d)`.
    embed_positions: Embedding,
    layers: Vec<EncoderLayer>,
    layer_norm: LayerNorm,
}

impl Encoder {
    fn init(cfg: &WhisperConfig, weights: Weights<'_>, device: &Device) -> Self {
        let d = cfg.d_model;
        Self {
            conv1: Conv1dConfig::new(cfg.num_mel_bins, d, 3)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .init(device),
            conv2: Conv1dConfig::new(d, d, 3)
                .with_stride(2)
                .with_padding(PaddingConfig1d::Explicit(1, 1))
                .init(device),
            embed_positions: EmbeddingConfig::new(cfg.max_source_positions, d).init(device),
            layers: (0..cfg.encoder_layers)
                .map(|layer| EncoderLayer::init(cfg, layer, weights, device))
                .collect(),
            layer_norm: layer_norm(d, device),
        }
    }

    /// `mel` `(1, num_mel_bins, 2 · max_source_positions)` to `(1,
    /// max_source_positions, d)`.
    #[must_use]
    pub fn forward(&self, mel: Tensor<3>) -> Tensor<3> {
        let xs = gelu(self.conv1.forward(mel));
        let xs = gelu(self.conv2.forward(xs)).swap_dims(1, 2);
        let [_, frames, d] = xs.dims();
        let positions = self
            .embed_positions
            .weight
            .val()
            .narrow(0, 0, frames)
            .reshape([1, frames, d]);
        let mut xs = xs + positions;
        for layer in &self.layers {
            xs = layer.forward(xs);
        }
        self.layer_norm.forward(xs)
    }
}

#[derive(Module, Debug)]
struct DecoderLayer {
    self_attn: Attention,
    self_attn_layer_norm: LayerNorm,
    encoder_attn: Attention,
    encoder_attn_layer_norm: LayerNorm,
    fc1: QLinear,
    fc2: QLinear,
    final_layer_norm: LayerNorm,
}

impl DecoderLayer {
    fn init(cfg: &WhisperConfig, layer: usize, weights: Weights<'_>, device: &Device) -> Self {
        let (d, ffn, heads) = (
            cfg.d_model,
            cfg.decoder_ffn_dim,
            cfg.decoder_attention_heads,
        );
        let prefix = |part: &str| format!("{DECODER_LAYERS}{layer}.{part}");
        Self {
            self_attn: Attention::init(d, heads, &prefix("self_attn"), weights, device),
            self_attn_layer_norm: layer_norm(d, device),
            encoder_attn: Attention::init(d, heads, &prefix("encoder_attn"), weights, device),
            encoder_attn_layer_norm: layer_norm(d, device),
            fc1: QLinear::init(
                &linear_config(d, ffn),
                &prefix("fc1.weight"),
                weights,
                device,
            ),
            fc2: QLinear::init(
                &linear_config(ffn, d),
                &prefix("fc2.weight"),
                weights,
                device,
            ),
            final_layer_norm: layer_norm(d, device),
        }
    }

    /// What follows the self-attention: the attention over the encoder's
    /// frames, `cross_k` and `cross_v`, and the MLP.
    fn rest(&self, xs: Tensor<3>, cross_k: Tensor<4>, cross_v: Tensor<4>) -> Tensor<3> {
        let xs = xs.clone()
            + self.encoder_attn.forward_over(
                self.encoder_attn_layer_norm.forward(xs),
                cross_k,
                cross_v,
            );
        let hidden = self.final_layer_norm.forward(xs.clone());
        xs + self.fc2.forward(gelu(self.fc1.forward(hidden)))
    }
}

/// A decoding step's position, on the device, and the cached positions its
/// attention reads: a bucket at least the position, so that the step is the
/// same launch for every position in it.
pub struct Step {
    pub position: Tensor<1, Int>,
    pub depth: usize,
}

/// What a transcription keeps on the device between decoder passes.
#[derive(Debug, Clone)]
pub struct DecoderState {
    /// The self-attention's keys and values, `(2 × layers, H, capacity, D)`:
    /// layer `i`'s keys at `2i`, its values at `2i + 1`. Written only in place,
    /// so that the buffer never moves under the captured steps that read it.
    self_kv: Tensor<4>,
    /// The keys and values of every layer's attention over the encoder's
    /// frames, `(2 × layers, H, frames, D)`, as [`Self::self_kv`] lays them out.
    cross_kv: Tensor<4>,
}

impl DecoderState {
    /// A state for `cfg`'s whole context, in `dtype`.
    #[must_use]
    pub fn new(cfg: &WhisperConfig, dtype: DType, device: &Device) -> Self {
        let heads = cfg.decoder_attention_heads;
        let head_dim = cfg.d_model / heads;
        let rows = 2 * cfg.decoder_layers;
        Self {
            self_kv: Tensor::zeros(
                [rows, heads, cfg.max_target_positions, head_dim],
                (device, dtype),
            ),
            cross_kv: Tensor::zeros(
                [rows, heads, cfg.max_source_positions, head_dim],
                (device, dtype),
            ),
        }
    }

    /// The positions the state holds.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.self_kv.dims()[2]
    }

    /// Stores the keys and values `new` `(2 × layers, H, 1, D)` of the token
    /// at the position `pos` (1) holds, in place.
    pub fn store(&mut self, new: Tensor<4>, pos: Tensor<1, Int>) {
        self.self_kv
            .inplace(|cache| cache.select_assign(2, pos, new, IndexingUpdateOp::Assign));
    }

    fn cross(&self, layer: usize) -> (Tensor<4>, Tensor<4>) {
        let at = |row| self.cross_kv.clone().narrow(0, row, 1);
        (at(2 * layer), at(2 * layer + 1))
    }

    fn cached(&self, layer: usize, depth: usize) -> (Tensor<4>, Tensor<4>) {
        let at = |row| self.self_kv.clone().narrow(0, row, 1).narrow(2, 0, depth);
        (at(2 * layer), at(2 * layer + 1))
    }
}

#[derive(Module, Debug)]
pub struct Decoder {
    embed_tokens: TiedEmbedding,
    /// `(max_target_positions, d)`.
    embed_positions: Embedding,
    layers: Vec<DecoderLayer>,
    layer_norm: LayerNorm,
}

impl Decoder {
    fn init(cfg: &WhisperConfig, weights: Weights<'_>, device: &Device) -> Self {
        Self {
            embed_tokens: TiedEmbedding::init(
                cfg.vocab_size,
                cfg.d_model,
                EMBED_TOKENS,
                weights,
                device,
            ),
            embed_positions: EmbeddingConfig::new(cfg.max_target_positions, cfg.d_model)
                .init(device),
            layers: (0..cfg.decoder_layers)
                .map(|layer| DecoderLayer::init(cfg, layer, weights, device))
                .collect(),
            layer_norm: layer_norm(cfg.d_model, device),
        }
    }

    fn dtype(&self) -> DType {
        self.embed_positions.weight.val().dtype()
    }

    /// Computes every layer's keys and values over the encoder's output
    /// `audio` `(1, frames, d)` into `state`, in place.
    pub fn attend_to(&self, audio: &Tensor<3>, state: &mut DecoderState) {
        let kv: Vec<Tensor<4>> = self
            .layers
            .iter()
            .flat_map(|layer| {
                let (k, v) = layer.encoder_attn.keys_values(audio.clone());
                [k, v]
            })
            .collect();
        let kv = Tensor::cat(kv, 0);
        let [rows, h, frames, d] = kv.dims();
        state
            .cross_kv
            .inplace(|cross| cross.slice_assign([0..rows, 0..h, 0..frames, 0..d], kv));
    }

    /// Runs the prompt `ids` from position 0 and returns the logits of its
    /// last position, in f32, `(vocab)`. Its keys and values are written into
    /// `state`.
    ///
    /// It runs over `padded` positions, at least its own, the ones past it
    /// repeating its last token, so that prompts of many lengths are one
    /// launch shape and their kernels are tuned once. The attention is causal,
    /// so the positions past the prompt change nothing at or before its last;
    /// and the keys and values they leave in `state` are each overwritten by
    /// the step at that position before any step reads them, since a step
    /// reads only the positions before its own.
    pub fn prompt(
        &self,
        ids: &[u32],
        padded: usize,
        state: &mut DecoderState,
        device: &Device,
    ) -> Tensor<1> {
        let real = ids.len();
        let len = padded.max(real);
        let ids: Vec<i64> = ids
            .iter()
            .chain(std::iter::repeat_n(&ids[real - 1], len - real))
            .copied()
            .map(i64::from)
            .collect();
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, len]), device);
        let [_, _, _, head_dim] = state.self_kv.dims();
        let positions = self
            .embed_positions
            .weight
            .val()
            .narrow(0, 0, len)
            .unsqueeze::<3>();
        let mut xs = self.embed_tokens.embed(ids, self.dtype()) + positions;
        for (i, layer) in self.layers.iter().enumerate() {
            let (out, k, v) = layer
                .self_attn
                .forward_prompt(layer.self_attn_layer_norm.forward(xs.clone()));
            let heads = k.dims()[1];
            let at = |row: usize| [row..row + 1, 0..heads, 0..len, 0..head_dim];
            state
                .self_kv
                .inplace(|cache| cache.slice_assign(at(2 * i), k));
            state
                .self_kv
                .inplace(|cache| cache.slice_assign(at(2 * i + 1), v));
            let (cross_k, cross_v) = state.cross(i);
            xs = layer.rest(xs + out, cross_k, cross_v);
        }
        let d = xs.dims()[2];
        let last = self.layer_norm.forward(xs.narrow(1, real - 1, 1));
        self.embed_tokens.logits(last.reshape([1, d]))
    }

    /// One token `token` `(1, 1)` at `step.position`, attending over the
    /// cache's positions before it: the logits, in f32, `(vocab)`, and the
    /// token's keys and values `(2 × layers, H, 1, D)`, which the caller
    /// stores with [`DecoderState::store`]. Reads `state` and writes nothing.
    #[must_use]
    pub fn step(
        &self,
        token: Tensor<2, Int>,
        step: &Step,
        state: &DecoderState,
    ) -> (Tensor<1>, Tensor<4>) {
        let position = self
            .embed_positions
            .weight
            .val()
            .select(0, step.position.clone())
            .unsqueeze::<3>();
        let mut xs = self.embed_tokens.embed(token, self.dtype()) + position;
        let mut kvs = Vec::with_capacity(self.layers.len());
        for (i, layer) in self.layers.iter().enumerate() {
            let (cached_k, cached_v) = state.cached(i, step.depth);
            let (out, kv) = layer.self_attn.forward_step(
                layer.self_attn_layer_norm.forward(xs.clone()),
                cached_k,
                cached_v,
                step,
            );
            kvs.push(kv);
            let (cross_k, cross_v) = state.cross(i);
            xs = layer.rest(xs + out, cross_k, cross_v);
        }
        let d = xs.dims()[2];
        let hidden = self.layer_norm.forward(xs).reshape([1, d]);
        (self.embed_tokens.logits(hidden), Tensor::cat(kvs, 0))
    }
}

/// The checkpoint's top-level module, `model`.
#[derive(Module, Debug)]
pub struct WhisperModel {
    pub encoder: Encoder,
    pub decoder: Decoder,
}

/// The checkpoint as a module, so that the store's paths are its names.
#[derive(Module, Debug)]
pub struct Checkpoint {
    pub model: WhisperModel,
}

impl Checkpoint {
    /// The model `cfg` describes, its weights kept as `weights` says.
    #[must_use]
    pub fn init(cfg: &WhisperConfig, weights: Weights<'_>, device: &Device) -> Self {
        Self {
            model: WhisperModel {
                encoder: Encoder::init(cfg, weights, device),
                decoder: Decoder::init(cfg, weights, device),
            },
        }
    }

    /// Whether the head is blocks.
    #[must_use]
    pub fn head_is_blocks(&self) -> bool {
        self.model.decoder.embed_tokens.is_blocks()
    }

    /// How many of the projections are blocks, of how many.
    #[must_use]
    pub fn blocks_count(&self) -> (usize, usize) {
        let mut count = (0, 0);
        let mut tally = |linear: &QLinear| {
            count.1 += 1;
            if linear.is_blocks() {
                count.0 += 1;
            }
        };
        for layer in &self.model.encoder.layers {
            for l in [
                &layer.self_attn.q_proj,
                &layer.self_attn.k_proj,
                &layer.self_attn.v_proj,
                &layer.self_attn.out_proj,
                &layer.fc1,
                &layer.fc2,
            ] {
                tally(l);
            }
        }
        for layer in &self.model.decoder.layers {
            for a in [&layer.self_attn, &layer.encoder_attn] {
                for l in [&a.q_proj, &a.k_proj, &a.v_proj, &a.out_proj] {
                    tally(l);
                }
            }
            tally(&layer.fc1);
            tally(&layer.fc2);
        }
        count
    }
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    use super::*;

    fn tiny() -> WhisperConfig {
        WhisperConfig {
            d_model: 16,
            encoder_layers: 1,
            encoder_attention_heads: 2,
            encoder_ffn_dim: 32,
            decoder_layers: 2,
            decoder_attention_heads: 2,
            decoder_ffn_dim: 32,
            num_mel_bins: 80,
            max_source_positions: 8,
            max_target_positions: 32,
            vocab_size: 64,
            suppress_tokens: Vec::new(),
        }
    }

    fn values(t: Tensor<1>) -> Vec<f32> {
        t.into_data()
            .convert::<f32>()
            .try_into_vec::<f32>()
            .unwrap()
    }

    fn assert_close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() < 1e-4, "{i}: {x} and {y}");
        }
    }

    /// A padded prompt chooses as the prompt does, and the step after it reads
    /// none of what the padding left in the cache.
    #[test]
    fn a_padded_prompt_and_the_step_after_it_are_the_prompt_s() {
        let device = Device::flex();
        let cfg = tiny();
        let decoder = Checkpoint::init(&cfg, Weights::Dense, &device)
            .model
            .decoder;
        // Five tokens, so the step after them is at position 5.
        let ids = [3, 9, 27, 5, 11];
        let mut exact = DecoderState::new(&cfg, DType::F32, &device);
        let mut padded = DecoderState::new(&cfg, DType::F32, &device);
        assert_close(
            &values(decoder.prompt(&ids, ids.len(), &mut exact, &device)),
            &values(decoder.prompt(&ids, 16, &mut padded, &device)),
        );
        let step = Step {
            position: Tensor::from_data(TensorData::new(vec![5i64], [1]), &device),
            depth: 16,
        };
        let token = || Tensor::<2, Int>::from_data(TensorData::new(vec![7i64], [1, 1]), &device);
        let (after_exact, _) = decoder.step(token(), &step, &exact);
        let (after_padded, _) = decoder.step(token(), &step, &padded);
        assert_close(&values(after_exact), &values(after_padded));
    }
}
