// SPDX-License-Identifier: GPL-3.0-only
//! Greedy decoding, its steps captured as graphs and replayed.
//!
//! Run as plain operations, a step is hundreds of tensor operations, each
//! through Burn's fusion thread, and the host takes longer to queue them than
//! the GPU to run them. Captured once with [`capture`], a step replays as one
//! driver call (CUDA, HIP, Metal) or from prebuilt state (wgpu).
//!
//! A step reads the buffers it was captured with: the decoder's state, and
//! the token it feeds and the position it is at. It writes nothing in place —
//! Burn writes nothing in place while it captures — and returns the token it
//! chose, its scores when asked for, and the keys and values of the token it
//! fed. The host stores those after each replay, in place.
//!
//! A step attends over a bucket of the cache's first positions, its depth, so
//! that a handful of graphs, one per depth, serve every position. The state
//! is the decoder's whole context from the start, so it never grows, and the
//! graphs live as long as the engine: every window of every request replays
//! them.
//!
//! # Scores
//!
//! A scored step also returns what a word's confidence is made of
//! (`contract-draft.md` 1.3): the probability of its choice under the softmax
//! at temperature 1, after the suppressed tokens are masked out, and the
//! [`TOP_K`] likeliest tokens with theirs. That is a log-sum-exp and [`TOP_K`]
//! argmaxes over the vocabulary, in the graph; the host stores the row by
//! position and reads every row of a window at once, at its end. A request
//! that asks for no words runs the unscored steps, which choose the same
//! tokens.
//!
//! Adapted from the Voxtral backend's decoder (`super-voice-voxtral`,
//! `src/voxtral/decode.rs`), itself from S1-mini's.

// `slice_assign` takes one range per dimension, in an array.
#![allow(clippy::single_range_in_vec_init)]

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use burn::prelude::*;
use burn::tensor::{DType, Graph, IndexingUpdateOp, capture};
use burn_std::RuntimeKind;

use crate::whisper::model::{Decoder, DecoderState, Step};

/// How many of the likeliest tokens a scored step keeps: the choice and four
/// alternatives.
pub const TOP_K: usize = 5;

/// The smallest attention depth a step uses.
pub const MIN_DEPTH: usize = 64;

/// The depth a step at `pos` attends over, in a cache of `capacity`
/// positions: the smallest power of two past its position, at least
/// [`MIN_DEPTH`] and at most the capacity.
#[must_use]
pub fn depth_for(pos: usize, capacity: usize) -> usize {
    (pos + 1).next_power_of_two().max(MIN_DEPTH).min(capacity)
}

/// What chooses a token from the logits, on the device.
#[derive(Clone, Debug)]
pub struct Chooser {
    /// `(vocab)`, f32: zero, or minus infinity for a suppressed token.
    suppress: Tensor<1>,
    /// `(vocab)`: every token's id, to mask a chosen one out.
    ids: Tensor<1, Int>,
}

impl Chooser {
    /// A chooser over `vocab` tokens that never picks `suppressed`.
    ///
    /// # Panics
    ///
    /// If `vocab` does not fit in an `i64`.
    #[must_use]
    pub fn new(vocab: usize, suppressed: &[u32], device: &Device) -> Self {
        let mut mask = vec![0f32; vocab];
        for &id in suppressed {
            if let Some(slot) = mask.get_mut(id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        let vocab_i64 = i64::try_from(vocab).expect("a vocabulary fits in i64");
        Self {
            suppress: Tensor::from_data(TensorData::new(mask, [vocab]), (device, DType::F32)),
            ids: Tensor::arange(0..vocab_i64, device),
        }
    }

    /// The token `logits` (vocab), f32, choose, `(1)`, and when `scored` the
    /// scores row `(2 · TOP_K)`, f32: the [`TOP_K`] likeliest tokens'
    /// probabilities, the choice's first, then their ids.
    ///
    /// # Panics
    ///
    /// Never: [`TOP_K`] is at least one.
    #[must_use]
    pub fn choose(&self, logits: Tensor<1>, scored: bool) -> (Tensor<1, Int>, Option<Tensor<1>>) {
        let logits = logits + self.suppress.clone();
        if !scored {
            return (logits.argmax(0), None);
        }
        let [vocab] = logits.dims();
        let max = logits.clone().max();
        let lse = max.clone() + (logits.clone() - max.expand([vocab])).exp().sum().log();
        let mut rest = logits;
        let mut ids = Vec::with_capacity(TOP_K);
        let mut values = Vec::with_capacity(TOP_K);
        for k in 0..TOP_K {
            let id = rest.clone().argmax(0);
            values.push(rest.clone().select(0, id.clone()));
            if k + 1 < TOP_K {
                let chosen = self.ids.clone().equal(id.clone().expand([vocab]));
                rest = rest.mask_fill(chosen, f32::NEG_INFINITY);
            }
            ids.push(id);
        }
        let probs = (Tensor::cat(values, 0) - lse.expand([TOP_K])).exp();
        let ids_f = Tensor::cat(ids.clone(), 0).float().cast(DType::F32);
        let token = ids.into_iter().next().expect("TOP_K is at least one");
        (token, Some(Tensor::cat(vec![probs, ids_f], 0)))
    }
}

/// What the captured steps read besides the model, shared by all of them and
/// by the host, which writes them between replays.
struct StepState {
    decoder: DecoderState,
    /// The token a step feeds and its position, (2).
    inputs: Tensor<1, Int>,
    /// `(capacity, 2 · TOP_K)`, f32: the scores row of the choice made at
    /// every position.
    scores: Tensor<2>,
}

/// What a step returns: the token it chose, (1), its scores row when it is a
/// scored step, and the keys and values of the token it fed.
type StepOutput = (Tensor<1, Int>, Option<Tensor<1>>, Tensor<4>);

/// A captured step.
type Captured = Graph<StepOutput, Box<dyn FnMut() -> StepOutput + Send>>;

/// The token a step is fed.
// One lives at a time, for the call it is passed to.
#[allow(clippy::large_enum_variant)]
pub enum Fed {
    /// Chosen by the host: the prompt's choice.
    Host(u32),
    /// The choice a previous step left on the device, (1).
    Device(Tensor<1, Int>),
}

/// The decoder's state and its steps, captured, kept for the engine's life.
pub struct StepDecoder {
    state: Arc<Mutex<StepState>>,
    steps: HashMap<(usize, bool), Captured>,
    decoder: Decoder,
    chooser: Chooser,
    device: Device,
    /// How many steps were captured.
    captures: usize,
}

impl StepDecoder {
    #[must_use]
    pub fn new(decoder: &Decoder, chooser: Chooser, state: DecoderState, device: &Device) -> Self {
        let capacity = state.capacity();
        Self {
            state: Arc::new(Mutex::new(StepState {
                decoder: state,
                inputs: Tensor::zeros([2], device),
                scores: Tensor::zeros([capacity, 2 * TOP_K], (device, DType::F32)),
            })),
            steps: HashMap::new(),
            decoder: decoder.clone(),
            chooser,
            device: device.clone(),
            captures: 0,
        }
    }

    /// The shared state. The engine runs one request at a time, so it is
    /// never contended; the lock is what lets the engine move between threads.
    fn lock(&self) -> MutexGuard<'_, StepState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The positions the state holds.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.lock().decoder.capacity()
    }

    /// How many steps were captured so far.
    #[must_use]
    pub fn captures(&self) -> usize {
        self.captures
    }

    #[must_use]
    pub fn chooser(&self) -> &Chooser {
        &self.chooser
    }

    /// Runs `f` on the decoder's state: a window's encoder output, a prompt.
    pub fn with_state<T>(&mut self, f: impl FnOnce(&mut DecoderState) -> T) -> T {
        f(&mut self.lock().decoder)
    }

    /// Writes the scores row `row` `(2 · TOP_K)` as the one of the choice made
    /// at `pos`: the prompt's, which runs outside the steps.
    pub fn write_scores(&mut self, pos: usize, row: Tensor<1>) {
        let pos = position(pos, &self.device);
        self.lock().scores.inplace(|scores| {
            scores.select_assign(0, pos, row.unsqueeze::<2>(), IndexingUpdateOp::Assign)
        });
    }

    /// Queues the step that feeds `token` at `pos`, scored or not, and returns
    /// the token it chooses, on the device: an output of the captured step,
    /// which its next replay overwrites, so it is read, or fed, before that
    /// one is queued.
    pub fn enqueue(&mut self, pos: usize, token: Fed, scored: bool) -> Tensor<1, Int> {
        let depth = depth_for(pos, self.capacity());
        let at = position(pos, &self.device);
        let inputs = match token {
            Fed::Host(token) => Tensor::cat(
                vec![
                    Tensor::<1, Int>::from_data([i64::from(token)], &self.device),
                    at.clone(),
                ],
                0,
            ),
            Fed::Device(token) => Tensor::cat(vec![token, at.clone()], 0),
        };
        // In place: the buffer is what the captured steps read.
        self.lock()
            .inputs
            .inplace(|buffer| buffer.slice_assign([0..2], inputs));
        let (next, row, kv) = match self.steps.entry((depth, scored)) {
            // Safety: every buffer the step reads or writes is kept alive by
            // the shared state, by the modules its closure owns or by the
            // graph; the writes before and after go through the same device
            // client and stream as the replay, and nothing else touches those
            // buffers meanwhile.
            Entry::Occupied(mut step) => unsafe { step.get_mut().replay() }.clone(),
            // A capture ends by running the step once, on the inputs just
            // written.
            Entry::Vacant(slot) => {
                self.captures += 1;
                slot.insert(capture_step(
                    &self.decoder,
                    &self.chooser,
                    &self.state,
                    depth,
                    scored,
                    &self.device,
                ))
                .output()
                .clone()
            }
        };
        // Also in place, for the steps at the next positions to read. The
        // position is this step's own, not the shared buffer's, which the next
        // step overwrites.
        let state = &mut *self.lock();
        state.decoder.store(kv, at.clone());
        if let Some(row) = row {
            state.scores.inplace(|buffer| {
                buffer.select_assign(0, at, row.unsqueeze::<2>(), IndexingUpdateOp::Assign)
            });
        }
        next
    }

    /// The scores rows of the choices made at positions `from..from + len`,
    /// `len × 2 · TOP_K` values.
    ///
    /// # Errors
    ///
    /// A failed read, which is the request's error.
    pub fn read_scores(&self, from: usize, len: usize) -> Result<Vec<f32>, String> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let scores = self.lock().scores.clone();
        scores
            .narrow(0, from, len)
            .try_into_data()
            .map_err(|err| format!("reading the scores failed: {err}"))?
            .convert::<f32>()
            .try_into_vec::<f32>()
            .map_err(|err| format!("reading the scores failed: {err:?}"))
    }
}

impl Drop for StepDecoder {
    fn drop(&mut self) {
        // The graphs go before the buffers they were captured on.
        self.steps.clear();
    }
}

/// `pos` as a one-element tensor on `device`.
fn position(pos: usize, device: &Device) -> Tensor<1, Int> {
    let pos = i64::try_from(pos).expect("a position fits in i64");
    Tensor::<1, Int>::from_data([pos], device)
}

/// Captures the step attending over `depth` positions of the cache in `state`.
fn capture_step(
    decoder: &Decoder,
    chooser: &Chooser,
    state: &Arc<Mutex<StepState>>,
    depth: usize,
    scored: bool,
    device: &Device,
) -> Captured {
    let decoder = decoder.clone();
    let chooser = chooser.clone();
    let state = Arc::clone(state);
    let mut run: Box<dyn FnMut() -> StepOutput + Send> = Box::new(move || {
        let state = &*state.lock().unwrap_or_else(PoisonError::into_inner);
        let token = state.inputs.clone().narrow(0, 0, 1).reshape([1, 1]);
        let step = Step {
            position: state.inputs.clone().narrow(0, 1, 1),
            depth,
        };
        let (logits, kv) = decoder.step(token, &step, &state.decoder);
        let (next, row) = chooser.choose(logits, scored);
        (next, row, kv)
    });
    // Compiled and autotuned outside the capture: tuning allocates the buffers
    // of every candidate it benchmarks, which a capture would keep. The step
    // writes nothing, so running it is harmless.
    let _ = run().0.into_data();
    capture(device, run)
}

/// Starts reading `token` now, in stream order: an ordinary read copies the
/// bytes only once they are first looked at, after whatever was queued
/// meanwhile, the next step included.
pub fn start_read(
    token: Tensor<1, Int>,
) -> impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>> {
    eager_reads(|| token.into_data_async())
}

/// Held while [`eager_reads`] has every read of the process declared eager:
/// the kind is one process-wide switch.
static EAGER_READS: Mutex<()> = Mutex::new(());

/// Runs `read` with the reads it starts declared eager, then puts back the
/// kind it found, on a panic too.
fn eager_reads<T>(read: impl FnOnce() -> T) -> T {
    /// Restores the kind when dropped, before it releases the lock.
    struct Restore {
        kind: RuntimeKind,
        _held: MutexGuard<'static, ()>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            burn_std::set_runtime_kind(self.kind);
        }
    }
    let held = EAGER_READS.lock().unwrap_or_else(PoisonError::into_inner);
    let _restore = Restore {
        kind: burn_std::runtime_kind(),
        _held: held,
    };
    burn_std::set_runtime_kind(RuntimeKind::Async);
    read()
}

/// The token `read` was started on.
///
/// # Errors
///
/// A failed read, which is the request's error.
pub fn finish_read(
    read: impl Future<Output = Result<TensorData, burn::tensor::ExecutionError>>,
) -> Result<u32, String> {
    let data =
        burn::tensor::read_sync(read).map_err(|err| format!("reading the token failed: {err}"))?;
    let value = data
        .convert::<i64>()
        .iter::<i64>()
        .next()
        .ok_or("a token tensor holds one value")?;
    u32::try_from(value).map_err(|_| "the argmax is not a token id".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depths_hold_the_position_and_stop_at_the_capacity() {
        assert_eq!(depth_for(0, 448), MIN_DEPTH);
        assert_eq!(depth_for(63, 448), 64);
        assert_eq!(depth_for(64, 448), 128);
        assert_eq!(depth_for(300, 448), 448);
        assert_eq!(depth_for(447, 448), 448);
        for pos in 0..448 {
            assert!(depth_for(pos, 448) > pos);
        }
    }
}
