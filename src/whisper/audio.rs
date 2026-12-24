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
//! A clip longer than one window is cut where it is quietest near each
//! window's end ([`window_starts`]), and every window is the spectrogram of
//! its own samples and then silence. Read without timestamps, the model
//! writes a window that ends in silence to its end, and stops short of the end
//! of one that speech runs out of: it leaves what it takes for an unfinished
//! segment to the next window, which OpenAI's decoder then starts at the last
//! timestamp. Windows cut every 30 seconds lost those words.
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
/// The most samples a window holds when another follows it: a second less
/// than it reads, so that it ends in silence the model can tell from a breath.
const LATEST_CUT: usize = CHUNK_SAMPLES - SAMPLE_RATE as usize;
/// How far before [`LATEST_CUT`] a window may end: the cut is looked for in
/// these samples. Speech seldom runs eight seconds without a gap between two
/// words.
const CUT_SEARCH: usize = 8 * SAMPLE_RATE as usize;
/// Half the stretch whose energy says how quiet a place is, in hops: 0.15 s
/// on either side of the cut. A stretch that long is a pause between phrases
/// before it is the closure of a consonant.
const QUIET_HOPS: usize = 15;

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

/// The sample each window of `samples` starts at: the first at 0, and each
/// one after it where the one before was cut.
///
/// A clip of one window or less is not cut. In a longer one, a window that
/// another follows ends in the middle of the quietest stretch of
/// 2 · [`QUIET_HOPS`] hops whose middle lies in the [`CUT_SEARCH`] samples
/// up to [`LATEST_CUT`], the last such stretch when several are as quiet, so
/// that no word is cut where there is a gap to cut in. Where there is none,
/// the cut falls where the speech is weakest.
#[must_use]
pub fn window_starts(samples: &[f32]) -> Vec<usize> {
    let mut starts = vec![0];
    let mut start = 0;
    while samples.len() - start > CHUNK_SAMPLES {
        start = quietest(samples, start + LATEST_CUT - CUT_SEARCH, start + LATEST_CUT);
        starts.push(start);
    }
    starts
}

/// The middle of the quietest stretch of `samples` among those whose middle
/// is `from`, a whole number of hops after it, or `to`: the last of them when
/// several are as quiet. The stretches lie within `samples`.
fn quietest(samples: &[f32], from: usize, to: usize) -> usize {
    let half = QUIET_HOPS * HOP_LENGTH;
    let mut cut = from;
    let mut least = f64::INFINITY;
    for middle in (from..=to).step_by(HOP_LENGTH) {
        let energy: f64 = samples[middle - half..middle + half]
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum();
        if energy <= least {
            least = energy;
            cut = middle;
        }
    }
    cut
}

/// The spectrogram of `samples` in as many windows as [`window_starts`] cuts
/// the clip into, at least one. A window's frames past its samples are the
/// spectrogram of silence, as OpenAI's decoder reads the end of a clip.
///
/// The loudest frame of the whole clip sets the floor of every window, as it
/// does where the clip's spectrogram is computed in one piece.
#[must_use]
pub fn windows(samples: &[f32], filters: &[f32], n_mels: usize) -> Windows {
    let starts = window_starts(samples);
    let mut data = Vec::with_capacity(starts.len() * n_mels * CHUNK_FRAMES);
    for (window, &start) in starts.iter().enumerate() {
        let end = starts.get(window + 1).copied().unwrap_or(samples.len());
        data.extend(mel_energies(
            &samples[start..end],
            CHUNK_FRAMES,
            filters,
            n_mels,
        ));
    }
    scale(&mut data);
    Windows {
        data,
        count: starts.len(),
        n_mels,
    }
}

/// The log10 mel energies of the first `frames` frames of `samples`, with
/// silence after the samples: `(n_mels, frames)`, row-major. Not yet floored
/// and scaled; see [`scale`].
///
/// whisper.cpp's spectrogram: a frame starts at its hop, and the power of
/// every bin but the first and the Nyquist one counts its mirror image too.
///
/// # Panics
///
/// If a thread computing a share of the frames panics.
fn mel_energies(samples: &[f32], frames: usize, filters: &[f32], n_mels: usize) -> Vec<f32> {
    let n_len = frames;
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
    mel
}

/// Floors the log10 mel energies `mel` eight below their maximum and scales
/// them to what the encoder reads, as whisper.cpp does.
fn scale(mel: &mut [f32]) {
    let floor = mel.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.0;
    for m in mel {
        *m = m.max(floor) / 4.0 + 1.0;
    }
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

    /// `seconds` of a tone at a level speech has.
    fn tone(seconds: usize) -> Vec<f32> {
        #[allow(clippy::cast_precision_loss)]
        (0..seconds * SAMPLE_RATE as usize)
            .map(|i| 0.3 * (i as f32 * 0.2).sin())
            .collect()
    }

    /// The sample `seconds` and `hundredths` into a clip.
    fn at(seconds: usize, hundredths: usize) -> usize {
        seconds * SAMPLE_RATE as usize + hundredths * HOP_LENGTH
    }

    /// The spectrogram of a whole clip in one piece, as every clip was read
    /// before a long one was cut where it is quiet: `(n_mels, frames)`,
    /// row-major, where `frames` is the sample count over the hop, rounded up
    /// to a half window, plus one more half window.
    fn whole_spectrogram(samples: &[f32], filters: &[f32], n_mels: usize) -> (Vec<f32>, usize) {
        let half = CHUNK_FRAMES / 2;
        let frames = (samples.len() / HOP_LENGTH).div_ceil(half) * half + half;
        let mut mel = mel_energies(samples, frames, filters, n_mels);
        scale(&mut mel);
        (mel, frames)
    }

    /// Whether frame `t` of `window` is silence: every bin at the floor.
    fn silent(window: &[f32], n_mels: usize, t: usize, floor: f32) -> bool {
        (0..n_mels).all(|m| window[m * CHUNK_FRAMES + t].to_bits() == floor.to_bits())
    }

    #[test]
    fn a_clip_takes_the_windows_it_spans() {
        let filters = mel_filters(80).unwrap();
        // A steady sound has no quiet place, so a window another follows
        // holds all it may: 29 s.
        for (seconds, expected) in [(1, 1), (30, 1), (31, 2), (59, 2), (60, 3), (61, 3)] {
            let samples = vec![0.01f32; seconds * 16_000];
            let w = windows(&samples, &filters, 80);
            assert_eq!(w.count, expected, "{seconds} s");
            assert_eq!(w.data.len(), expected * 80 * CHUNK_FRAMES);
        }
    }

    /// A clip of one window is read as it was before long clips were cut
    /// where they are quiet, to the bit: its spectrogram's first frames,
    /// padding included.
    #[test]
    fn a_clip_of_one_window_is_read_as_before() {
        let filters = mel_filters(128).unwrap();
        for samples in [5 * 16_000, 30 * 16_000 - 77, 30 * 16_000] {
            #[allow(clippy::cast_precision_loss)]
            let samples: Vec<f32> = (0..samples).map(|i| (i as f32 * 0.01).sin()).collect();
            let (mel, frames) = whole_spectrogram(&samples, &filters, 128);
            let w = windows(&samples, &filters, 128);
            assert_eq!(w.count, 1);
            for m in 0..128 {
                for t in 0..CHUNK_FRAMES {
                    assert_eq!(
                        w.window(0)[m * CHUNK_FRAMES + t].to_bits(),
                        mel[m * frames + t].to_bits(),
                        "{} samples, bin {m}, frame {t}",
                        samples.len()
                    );
                }
            }
        }
    }

    /// Speech that runs across second 30 with a pause before it: the first
    /// window ends in the pause and is silence from there, and the second
    /// starts there. Cut at second 30, the first window ran out in the middle
    /// of the speech, and the model left the words after the pause to a
    /// second window that began past them.
    #[test]
    fn a_window_another_follows_ends_in_a_pause_and_then_silence() {
        let mut samples = tone(40);
        samples[at(26, 0)..at(26, 40)].fill(0.0);
        // The last 0.3 s that lie in the pause are around second 26.25.
        let cut = at(26, 25);
        assert_eq!(window_starts(&samples), [0, cut]);

        let filters = mel_filters(80).unwrap();
        let w = windows(&samples, &filters, 80);
        assert_eq!(w.count, 2);
        let floor = w.data.iter().copied().fold(f32::INFINITY, f32::min);
        let (first, second) = (w.window(0), w.window(1));
        let pause = at(26, 0) / HOP_LENGTH;
        // A frame reaches 2.5 hops on, so the last ones before the pause
        // hold some of it.
        assert!((0..pause - 3).all(|t| !silent(first, 80, t, floor)));
        assert!((pause..CHUNK_FRAMES).all(|t| silent(first, 80, t, floor)));
        // The second window is the clip from the cut on: the rest of the
        // pause, the tone to the clip's end, then silence.
        let (resumes, ends) = (
            (at(26, 40) - cut) / HOP_LENGTH,
            (samples.len() - cut) / HOP_LENGTH,
        );
        assert!((0..resumes - 3).all(|t| silent(second, 80, t, floor)));
        assert!((resumes..ends - 3).all(|t| !silent(second, 80, t, floor)));
        assert!((ends..CHUNK_FRAMES).all(|t| silent(second, 80, t, floor)));
    }

    /// Without a pause the cut falls where the sound is weakest, and a gap
    /// too short to hold the stretch that is measured does not draw it.
    #[test]
    fn a_clip_without_a_pause_is_cut_where_it_is_weakest() {
        let mut samples = tone(40);
        for s in &mut samples[at(23, 0)..at(23, 50)] {
            *s *= 0.5;
        }
        samples[at(27, 0)..at(27, 5)].fill(0.0);
        let starts = window_starts(&samples);
        assert_eq!(starts.len(), 2);
        assert!(
            (at(23, 15)..=at(23, 35)).contains(&starts[1]),
            "cut at sample {}",
            starts[1]
        );
    }

    /// Every sample is in one window and only one, a window another follows
    /// leaves a second of silence, and only a clip longer than a window is
    /// cut.
    #[test]
    fn windows_leave_nothing_out_and_repeat_nothing() {
        for len in [
            0,
            1,
            CHUNK_SAMPLES,
            CHUNK_SAMPLES + 1,
            45 * 16_000 + 7,
            100 * 16_000,
        ] {
            // A sound that rises and falls, so that the cuts are not all at
            // the latest place.
            #[allow(clippy::cast_precision_loss)]
            let samples: Vec<f32> = (0..len)
                .map(|i| (i as f32 * 0.2).sin() * (i as f32 * 0.0001).sin())
                .collect();
            let starts = window_starts(&samples);
            assert_eq!(starts[0], 0);
            assert_eq!(starts.len() == 1, len <= CHUNK_SAMPLES, "{len} samples");
            for pair in starts.windows(2) {
                let held = pair[1] - pair[0];
                assert!(
                    (LATEST_CUT - CUT_SEARCH..=LATEST_CUT).contains(&held),
                    "{len} samples: a window of {held}"
                );
            }
            assert!(len - starts[starts.len() - 1] <= CHUNK_SAMPLES);
        }
    }
}
