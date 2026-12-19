// SPDX-License-Identifier: GPL-3.0-only
//! Projections kept as Q4_K and Q6_K blocks on the GPU.
//!
//! The checkpoints ship f16 weights. `burn-kquant` keeps llama.cpp's k-quant
//! blocks instead and computes with them:
//!
//! - one row times a matrix's transpose, a decoding step's product, reads each
//!   block once and unpacks it in registers, so a step reads about a third of
//!   the bytes it reads in f16;
//! - more rows, a prompt or the encoder's frames, unpack the matrix into a
//!   scratch that the tuned matmul then multiplies, at the speed of f16.
//!
//! The blocks are made as the weights are read, by `burn-kquant`'s loader (see
//! [`super::Precision`]): its quantizer is llama.cpp's reference one, so the
//! blocks are the ones `llama-quantize` would write.
//!
//! Taken from the Voxtral backend's port (`super-voice-voxtral`,
//! `src/voxtral/kquant.rs`), with the bias kept beside the blocks: Whisper's
//! projections, but for the keys, have one.

use burn::module::{Param, ParamId};
use burn::nn::LinearConfig;
use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use burn_kquant::BlockKind;
use burn_kquant::loader::Quantizer;

/// How a model keeps its projection weights.
#[derive(Clone, Copy)]
pub enum Weights<'a> {
    /// Dense, in the compute type, filled in afterwards by the store.
    Dense,
    /// As blocks where the quantizer places them, made while the model is
    /// built; dense elsewhere.
    Blocks(&'a Quantizer),
}

impl Weights<'_> {
    /// The blocks of `name`, a `rows × cols` matrix, on `device`, where there
    /// are any.
    #[must_use]
    pub fn blocks(
        self,
        name: &str,
        rows: usize,
        cols: usize,
        device: &Device,
    ) -> Option<(BlockKind, Param<Tensor<1, Int>>)> {
        let Weights::Blocks(quantizer) = self else {
            return None;
        };
        let (kind, words) = quantizer.blocks(name, rows, cols)?;
        let len = words.len();
        let blocks =
            Tensor::<1, Int>::from_data(TensorData::new(words, [len]), (device, DType::U32));
        Some((kind, Param::initialized(ParamId::new(), blocks)))
    }
}

/// A linear layer whose weight is dense or blocks.
///
/// The dense weight and the bias are [`burn::nn::Linear`]'s parameters, named
/// as there, so a checkpoint's paths are the same for both; the bias stays
/// dense beside the blocks.
#[derive(Module, Debug)]
pub struct QLinear {
    weight: Option<Param<Tensor<2>>>,
    bias: Option<Param<Tensor<1>>>,
    blocks: Option<Param<Tensor<1, Int>>>,
    d_input: usize,
    d_output: usize,
}

impl QLinear {
    /// The layer `config` describes, its weight the checkpoint's tensor `name`
    /// as blocks where `weights` has them.
    #[must_use]
    pub fn init(config: &LinearConfig, name: &str, weights: Weights<'_>, device: &Device) -> Self {
        let blocks = weights
            .blocks(name, config.d_output, config.d_input, device)
            .map(|(_, blocks)| blocks);
        let linear = config.init(device);
        Self {
            weight: blocks.is_none().then_some(linear.weight),
            bias: linear.bias,
            blocks,
            d_input: config.d_input,
            d_output: config.d_output,
        }
    }

    /// Whether the weight is blocks.
    #[must_use]
    pub fn is_blocks(&self) -> bool {
        self.blocks.is_some()
    }

    /// `xs` (…, `d_input`) times the weight's transpose, plus the bias: (…,
    /// `d_output`).
    ///
    /// # Panics
    ///
    /// If the layer has neither blocks nor a weight, which no load makes.
    pub fn forward<const D: usize>(&self, xs: Tensor<D>) -> Tensor<D> {
        let bias = self.bias.as_ref().map(Param::val);
        let Some(blocks) = &self.blocks else {
            let weight = self.weight.as_ref().expect("a dense layer has its weight");
            return burn::tensor::module::linear(xs, weight.val(), bias);
        };
        let dims = xs.dims();
        let rows: usize = dims[..D - 1].iter().product();
        let xs = xs.reshape([rows, self.d_input]);
        let out = if rows == 1 {
            burn_kquant::matvec(xs, blocks.val(), self.d_output)
        } else {
            // Many rows: the whole matrix, unpacked into a scratch the matmul
            // reads as it reads a dense weight.
            let dtype = xs.dtype();
            let weight =
                burn_kquant::dequantize_all(blocks.val(), self.d_output, self.d_input, dtype);
            xs.matmul(weight.transpose())
        };
        let out = match bias {
            Some(bias) => out + bias.unsqueeze::<2>(),
            None => out,
        };
        let mut shape = dims;
        shape[D - 1] = self.d_output;
        out.reshape(shape)
    }
}

/// The decoder's token embedding, whose transpose is also the output head.
///
/// Dense, the one table serves both. With blocks, the head is a Q6_K matrix
/// (or what the mix places) and the lookups unpack their rows from it, so the
/// table is held once either way.
#[derive(Module, Debug)]
pub struct TiedEmbedding {
    weight: Option<Param<Tensor<2>>>,
    blocks: Option<Param<Tensor<1, Int>>>,
    vocab: usize,
    hidden: usize,
}

impl TiedEmbedding {
    /// The table `vocab × hidden`, the checkpoint's tensor `name`, as blocks
    /// where `weights` has them.
    #[must_use]
    pub fn init(
        vocab: usize,
        hidden: usize,
        name: &str,
        weights: Weights<'_>,
        device: &Device,
    ) -> Self {
        let blocks = weights
            .blocks(name, vocab, hidden, device)
            .map(|(_, blocks)| blocks);
        let weight = blocks.is_none().then(|| {
            burn::nn::EmbeddingConfig::new(vocab, hidden)
                .init(device)
                .weight
        });
        Self {
            weight,
            blocks,
            vocab,
            hidden,
        }
    }

    /// Whether the table is blocks.
    #[must_use]
    pub fn is_blocks(&self) -> bool {
        self.blocks.is_some()
    }

    /// The rows `ids` (1, L): (1, L, hidden), in `dtype`.
    #[must_use]
    pub fn embed(&self, ids: Tensor<2, Int>, dtype: DType) -> Tensor<3> {
        let [b, l] = ids.dims();
        let ids = ids.reshape([b * l]);
        let rows = match (&self.weight, &self.blocks) {
            (Some(weight), _) => weight.val().select(0, ids),
            (None, Some(blocks)) => {
                burn_kquant::dequantize_rows(blocks.val(), ids, self.vocab, self.hidden, dtype)
            }
            (None, None) => unreachable!("an embedding has its table"),
        };
        rows.reshape([b, l, self.hidden])
    }

    /// The logits of one hidden state `xs` (1, hidden), in f32: (vocab).
    #[must_use]
    pub fn logits(&self, xs: Tensor<2>) -> Tensor<1> {
        let logits = match (&self.weight, &self.blocks) {
            (Some(weight), _) => xs.matmul(weight.val().transpose()),
            (None, Some(blocks)) => burn_kquant::matvec(xs, blocks.val(), self.vocab),
            (None, None) => unreachable!("an embedding has its table"),
        };
        logits.cast(DType::F32).reshape([self.vocab])
    }
}
