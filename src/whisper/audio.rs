// SPDX-License-Identifier: GPL-3.0-only
//! 16 kHz samples to the log-mel spectrogram the encoder reads.
//!
//! The whisper.cpp algorithm candle's Whisper uses, as the Voxtral backend
//! ported it operation for operation (`super-voice-voxtral`,
//! `src/voxtral/audio.rs`), so that the features are the ones the candle
//! backend computed: frames start at their hop, the power of every bin but the
//! first and the Nyquist one counts its mirror image too, and the spectrogram
//! is rounded up to a half window and given one more half window of silence.
//!
//! Plain Rust on the host: a few milliseconds a clip.

use std::f32::consts::PI;

pub const SAMPLE_RATE: u32 = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
/// Samples in the 30-second windows the model reads audio in.
pub const CHUNK_SAMPLES: usize = 480_000;
/// Mel frames per window.
pub const CHUNK_FRAMES: usize = CHUNK_SAMPLES / HOP_LENGTH;
/// The frames whisper.cpp pads the spectrogram with and rounds it up to: half
/// a window.
const PAD_FRAMES: usize = CHUNK_FRAMES / 2;

/// The 80-bin filter bank of every Whisper before large-v3.
const MEL_FILTERS_80: &[u8] = include_bytes!("../data/melfilters.bytes");
/// The 128-bin filter bank of large-v3 and large-v3-turbo.
const MEL_FILTERS_128: &[u8] = include_bytes!("../data/melfilters128.bytes");

/// The filter bank of `n_mels` rows of `N_FFT / 2 + 1` weights: `None` for a
/// size no Whisper uses.
#[must_use]
pub fn mel_filters(n_mels: usize) -> Option<Vec<f32>> {
    let bytes = match n_mels {
        80 => MEL_FILTERS_80,
        128 => MEL_FILTERS_128,
        _ => return None,
    };
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    )
}

/// The spectrogram of a clip cut into the 30-second windows the encoder
/// reads: `(count, n_mels, CHUNK_FRAMES)`, row-major.
#[derive(Debug, Clone)]
pub struct Windows {
    pub data: Vec<f32>,
    pub count: usize,
    pub n_mels: usize,
}

impl Windows {
    /// Window `i`, `(n_mels, CHUNK_FRAMES)`, row-major.
    #[must_use]
    pub fn window(&self, i: usize) -> &[f32] {
        let len = self.n_mels * CHUNK_FRAMES;
        &self.data[i * len..(i + 1) * len]
    }
}

/// The spectrogram of `samples` in as many 30-second windows as the clip
/// needs, at least one. The last window's frames past the clip are the
/// spectrogram of its padding, silence, as OpenAI's decoder reads them.
#[must_use]
pub fn windows(samples: &[f32], filters: &[f32], n_mels: usize) -> Windows {
    let mel = log_mel_spectrogram(samples, filters, n_mels);
    let frames = mel.len() / n_mels;
    let windows = samples.len().div_ceil(CHUNK_SAMPLES).max(1);
    let mut data = vec![0.0; windows * n_mels * CHUNK_FRAMES];
    for window in 0..windows {
        let start = window * CHUNK_FRAMES;
        let len = CHUNK_FRAMES.min(frames.saturating_sub(start));
        for m in 0..n_mels {
            let from = &mel[m * frames + start..m * frames + start + len];
            let to = (window * n_mels + m) * CHUNK_FRAMES;
            data[to..to + len].copy_from_slice(from);
        }
    }
    Windows {
        data,
        count: windows,
        n_mels,
    }
}

/// whisper.cpp's log-mel spectrogram: `(n_mels, frames)`, row-major, where
/// `frames` is the sample count over the hop, rounded up to a half window,
/// plus one more half window.
///
/// # Panics
///
/// If a thread computing a share of the frames panics.
pub fn log_mel_spectrogram(samples: &[f32], filters: &[f32], n_mels: usize) -> Vec<f32> {
    let n_len = (samples.len() / HOP_LENGTH).div_ceil(PAD_FRAMES) * PAD_FRAMES + PAD_FRAMES;
    let mut padded = samples.to_vec();
    padded.resize(n_len * HOP_LENGTH, 0.0);

    #[allow(clippy::cast_precision_loss)]
    let hann: Vec<f32> = (0..N_FFT)
        .map(|i| 0.5 * (1.0 - ((2.0 * PI * i as f32) / N_FFT as f32).cos()))
        .collect();

    // Each frame is independent of the others, so they are split across
    // threads in contiguous runs and scattered into place afterwards. Which
    // thread computes a frame does not change a bit of it.
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(12);
    let per_thread = n_len.div_ceil(threads);
    let runs: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..n_len)
            .step_by(per_thread)
            .map(|start| {
                let (hann, samples) = (&hann, &padded);
                let end = (start + per_thread).min(n_len);
                s.spawn(move || {
                    let mut out = Vec::with_capacity((end - start) * n_mels);
                    for frame in start..end {
                        mel_frame(hann, samples, filters, n_mels, frame, &mut out);
                    }
                    (start, out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a mel thread panicked"))
            .collect()
    });

    let mut mel = vec![0.0f32; n_mels * n_len];
    for (start, run) in runs {
        for (offset, frame) in run.chunks_exact(n_mels).enumerate() {
            for (m, &v) in frame.iter().enumerate() {
                mel[m * n_len + start + offset] = v;
            }
        }
    }

    let floor = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
    for m in &mut mel {
        *m = m.max(floor) / 4.0 + 1.0;
    }
    mel
}

/// Append the `n_mels` log10 energies of frame `frame` to `out`.
fn mel_frame(
    hann: &[f32],
    samples: &[f32],
    filters: &[f32],
    n_mels: usize,
    frame: usize,
    out: &mut Vec<f32>,
) {
    let n_fft = 1 + N_FFT / 2;
    let offset = frame * HOP_LENGTH;
    let available = samples.len() - offset;
    let mut windowed = vec![0.0f32; N_FFT];
    for j in 0..N_FFT.min(available) {
        windowed[j] = hann[j] * samples[offset + j];
    }

    let mut power = fft(&windowed);
    for j in 0..N_FFT {
        power[j] = power[2 * j] * power[2 * j] + power[2 * j + 1] * power[2 * j + 1];
    }
    for j in 1..N_FFT / 2 {
        let mirror = power[N_FFT - j];
        power[j] += mirror;
    }

    for m in 0..n_mels {
        let row = &filters[m * n_fft..(m + 1) * n_fft];
        let mut sum = 0.0f32;
        let mut k = 0;
        // Unrolled by four, as whisper.cpp does: the grouping is part of the
        // result, since float addition does not reassociate.
        while k < n_fft.saturating_sub(3) {
            sum += power[k] * row[k]
                + power[k + 1] * row[k + 1]
                + power[k + 2] * row[k + 2]
                + power[k + 3] * row[k + 3];
            k += 4;
        }
        while k < n_fft {
            sum += power[k] * row[k];
            k += 1;
        }
        out.push(sum.max(1e-10).log10());
    }
}

/// Recursive radix-2 FFT, falling back to a DFT on odd sizes. Returns
/// interleaved `re, im` pairs.
pub(crate) fn fft(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    if n == 1 {
        return vec![input[0], 0.0];
    }
    if n % 2 == 1 {
        return dft(input);
    }
    let even: Vec<f32> = input.iter().step_by(2).copied().collect();
    let odd: Vec<f32> = input.iter().skip(1).step_by(2).copied().collect();
    let even = fft(&even);
    let odd = fft(&odd);

    let mut out = vec![0.0; n * 2];
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f32;
    for k in 0..n / 2 {
        #[allow(clippy::cast_precision_loss)]
        let theta = (PI + PI) * k as f32 / n_f;
        let re = theta.cos();
        let im = -theta.sin();
        let (re_odd, im_odd) = (odd[2 * k], odd[2 * k + 1]);
        out[2 * k] = even[2 * k] + re * re_odd - im * im_odd;
        out[2 * k + 1] = even[2 * k + 1] + re * im_odd + im * re_odd;
        out[2 * (k + n / 2)] = even[2 * k] - re * re_odd + im * im_odd;
        out[2 * (k + n / 2) + 1] = even[2 * k + 1] - re * im_odd - im * re_odd;
    }
    out
}

/// The naive DFT. Returns interleaved `re, im` pairs.
fn dft(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    #[allow(clippy::cast_precision_loss)]
    let n_f = n as f32;
    let mut out = Vec::with_capacity(2 * n);
    for k in 0..n {
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (j, &x) in input.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let angle = (PI + PI) * k as f32 * j as f32 / n_f;
            re += x * angle.cos();
            im -= x * angle.sin();
        }
        out.push(re);
        out.push(im);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6)
    }

    #[test]
    fn fft_of_an_impulse() {
        let out = fft(&[0.0, 1.0, 0.0, 0.0]);
        assert!(
            close(&out, &[1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0]),
            "{out:?}"
        );
    }

    #[test]
    fn both_filter_banks_decode() {
        for n in [80, 128] {
            let f = mel_filters(n).unwrap();
            assert_eq!(f.len(), n * (N_FFT / 2 + 1));
            assert!(f.iter().all(|x| x.is_finite()));
        }
        assert!(mel_filters(64).is_none());
    }

    #[test]
    fn a_clip_takes_the_windows_it_spans() {
        let filters = mel_filters(80).unwrap();
        for (seconds, expected) in [(1, 1), (30, 1), (31, 2), (61, 3)] {
            let samples = vec![0.01f32; seconds * 16_000];
            let w = windows(&samples, &filters, 80);
            assert_eq!(w.count, expected, "{seconds} s");
            assert_eq!(w.data.len(), expected * 80 * CHUNK_FRAMES);
        }
    }

    /// The window is the spectrogram's first frames, padding included.
    #[test]
    fn a_window_is_the_spectrogram_s_frames() {
        #[allow(clippy::cast_precision_loss)]
        let samples: Vec<f32> = (0..5 * 16_000).map(|i| (i as f32 * 0.01).sin()).collect();
        let filters = mel_filters(128).unwrap();
        let mel = log_mel_spectrogram(&samples, &filters, 128);
        let frames = mel.len() / 128;
        let w = windows(&samples, &filters, 128);
        for m in [0, 17, 127] {
            for t in [0, 1, 600, CHUNK_FRAMES - 1] {
                assert_eq!(
                    w.window(0)[m * CHUNK_FRAMES + t].to_bits(),
                    mel[m * frames + t].to_bits()
                );
            }
        }
    }
}
