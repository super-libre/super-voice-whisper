// SPDX-License-Identifier: GPL-3.0-only
//! A transcript's words, each with the confidence of the tokens it was
//! decoded from, as `contract-draft.md` section 1 lays them out.
//!
//! - **Alignment.** The words, in order, are the transcript split at
//!   whitespace (1.2). The text is rebuilt here from the tokens' bytes, every
//!   character owned by the tokens that completed it; when the rebuilt text is
//!   not the transcript, no words are sent.
//! - **Score**, recipe `token_min` (1.3): the probability of the word's least
//!   likely token, leaving out tokens that are only punctuation within the
//!   word unless every one is.
//! - **Alternatives**: the other likeliest tokens at the word's first token,
//!   kept only where they begin a word as the chosen one does and are not a
//!   piece of the chosen word, as whole words are what the contract carries.
//!   A token can still be the start of a longer word; the step that would
//!   tell is not taken.

use serde::Serialize;
use tokenizers::Tokenizer;

/// What the decoder computed for one token it chose.
#[derive(Debug, Clone)]
pub struct Scored {
    pub id: u32,
    /// Its probability.
    pub prob: f32,
    /// The other likeliest tokens and their probabilities, likeliest first.
    pub alternatives: Vec<(u32, f32)>,
}

/// One word of a transcript, as the contract sends it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Word {
    pub text: String,
    pub score: f32,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<Alternative>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Alternative {
    pub text: String,
    pub score: f32,
}

/// The most alternatives a word carries (`contract-draft.md` 1.1).
const MAX_ALTERNATIVES: usize = 5;

/// The least probability an alternative has, as the lab's `roundtrip2.py`
/// takes them.
const MIN_ALTERNATIVE: f32 = 0.02;

/// GPT-2's map from the characters byte-level BPE writes to the bytes they
/// stand for, which Whisper's tokenizer uses.
fn byte_decoder() -> [Option<u8>; 512] {
    let mut table = [None; 512];
    let mut n = 0u32;
    for b in 0u8..=255 {
        let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
        let c = if printable {
            u32::from(b)
        } else {
            n += 1;
            255 + n
        };
        table[c as usize] = Some(b);
    }
    table
}

/// Turns token ids into bytes, and tells special tokens apart.
pub struct TokenBytes {
    /// Every token's bytes, `None` for a special one.
    bytes: Vec<Option<Vec<u8>>>,
}

impl TokenBytes {
    /// Reads every token of `tokenizer`. Tokens from `first_special` on, and
    /// any the tokenizer calls special, have no bytes.
    pub fn new(tokenizer: &Tokenizer, first_special: u32) -> Self {
        let decoder = byte_decoder();
        let size = tokenizer.get_vocab_size(true);
        let bytes = (0..u32::try_from(size).unwrap_or(u32::MAX))
            .map(|id| {
                if id >= first_special {
                    return None;
                }
                let token = tokenizer.id_to_token(id)?;
                token
                    .chars()
                    .map(|c| decoder.get(c as usize).copied().flatten())
                    .collect::<Option<Vec<u8>>>()
            })
            .collect();
        Self { bytes }
    }

    fn get(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize)?.as_deref()
    }
}

/// A character of the transcript and the tokens it came from, by index into
/// the scored tokens.
#[derive(Debug, Clone)]
struct Owned {
    c: char,
    owners: Vec<usize>,
}

/// The characters `tokens` decode to, each with the tokens whose bytes it
/// holds. Special tokens decode to nothing, as the tokenizer skips them.
fn characters(tokens: &[Scored], table: &TokenBytes, base: usize) -> Vec<Owned> {
    let mut out = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut owners: Vec<usize> = Vec::new();
    for (i, token) in tokens.iter().enumerate() {
        let Some(bytes) = table.get(token.id) else {
            continue;
        };
        pending.extend_from_slice(bytes);
        owners.push(base + i);
        let valid = match std::str::from_utf8(&pending) {
            Ok(s) => s.len(),
            Err(err) => err.valid_up_to(),
        };
        if valid == 0 {
            // An incomplete character, or bytes that never make one.
            if pending.len() >= 4 {
                out.push(Owned {
                    c: char::REPLACEMENT_CHARACTER,
                    owners: std::mem::take(&mut owners),
                });
                pending.clear();
            }
            continue;
        }
        let text = std::str::from_utf8(&pending[..valid]).expect("checked above");
        for c in text.chars() {
            out.push(Owned {
                c,
                owners: owners.clone(),
            });
        }
        pending.drain(..valid);
        owners = if pending.is_empty() {
            Vec::new()
        } else {
            vec![base + i]
        };
    }
    if !pending.is_empty() {
        out.push(Owned {
            c: char::REPLACEMENT_CHARACTER,
            owners,
        });
    }
    out
}

/// Whether `c` belongs to a script written without spaces, whose transcripts
/// get no words (`contract-draft.md` 1.2).
fn unspaced_script(c: char) -> bool {
    matches!(c as u32,
        0x0E00..=0x0EFF      // Thai, Lao
        | 0x0F00..=0x0FFF    // Tibetan
        | 0x1000..=0x109F    // Myanmar
        | 0x1780..=0x17FF    // Khmer
        | 0x3040..=0x30FF    // Hiragana, Katakana
        | 0x3400..=0x4DBF    // CJK extension A
        | 0x4E00..=0x9FFF    // CJK
        | 0xF900..=0xFAFF    // CJK compatibility
        | 0x20000..=0x2FFFF) // CJK extensions
}

fn is_punctuation(c: char) -> bool {
    !c.is_alphanumeric() && !c.is_whitespace()
}

/// The words of `transcript`, the windows' texts joined, from each window's
/// scored tokens, `None` when they cannot be traced to its text or it is in
/// a script without spaces.
///
/// Each window's text is the tokens' text with leading whitespace trimmed,
/// windows that decode to nothing are dropped, and the rest are joined by one
/// space and trimmed: what [`crate::inference`] does to make the transcript.
pub fn words(transcript: &str, windows: &[Vec<Scored>], table: &TokenBytes) -> Option<Vec<Word>> {
    if transcript.chars().any(unspaced_script) {
        return None;
    }
    let all: Vec<&Scored> = windows.iter().flatten().collect();
    let mut chars: Vec<Owned> = Vec::new();
    let mut base = 0;
    for window in windows {
        let mut text = characters(window, table, base);
        base += window.len();
        let start = text.iter().take_while(|o| o.c.is_whitespace()).count();
        text.drain(..start);
        if text.iter().all(|o| o.c.is_whitespace()) {
            continue;
        }
        if !chars.is_empty() {
            chars.push(Owned {
                c: ' ',
                owners: Vec::new(),
            });
        }
        chars.extend(text);
    }
    let end = chars.len()
        - chars
            .iter()
            .rev()
            .take_while(|o| o.c.is_whitespace())
            .count();
    chars.truncate(end);
    let rebuilt: String = chars.iter().map(|o| o.c).collect();
    if rebuilt != transcript.trim() {
        log::debug!("the scored tokens do not rebuild the transcript; sending no words");
        return None;
    }

    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].c.is_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && !chars[i].c.is_whitespace() {
            i += 1;
        }
        out.push(word(&chars[start..i], &all, table)?);
    }
    Some(out)
}

/// The word made of `chars`.
fn word(chars: &[Owned], tokens: &[&Scored], table: &TokenBytes) -> Option<Word> {
    let text: String = chars.iter().map(|o| o.c).collect();
    // Each token of the word, in order, and whether it holds anything here
    // but punctuation.
    let mut owners: Vec<(usize, bool)> = Vec::new();
    for o in chars {
        for &t in &o.owners {
            let wordy = !is_punctuation(o.c);
            match owners.iter_mut().find(|(seen, _)| *seen == t) {
                Some(entry) => entry.1 |= wordy,
                None => owners.push((t, wordy)),
            }
        }
    }
    let first = owners.first()?.0;
    let any_wordy = owners.iter().any(|&(_, w)| w);
    let score = owners
        .iter()
        .filter(|&&(_, wordy)| wordy || !any_wordy)
        .map(|&(t, _)| tokens[t].prob)
        .fold(f32::INFINITY, f32::min);
    if !score.is_finite() {
        return None;
    }
    let alternatives = alternatives(tokens[first], &text, table);
    Some(Word {
        text,
        score: score.clamp(0.0, 1.0),
        alternatives,
    })
}

/// The alternatives to a word `text` whose first token is `first`.
fn alternatives(first: &Scored, text: &str, table: &TokenBytes) -> Vec<Alternative> {
    let Some(chosen) = table.get(first.id) else {
        return Vec::new();
    };
    let starts_word = chosen.first() == Some(&b' ');
    let bare: String = text.chars().filter(|&c| !is_punctuation(c)).collect();
    let mut out: Vec<Alternative> = Vec::new();
    for &(id, prob) in &first.alternatives {
        let Some(bytes) = table.get(id) else {
            continue;
        };
        if (bytes.first() == Some(&b' ')) != starts_word {
            continue;
        }
        let Ok(guess) = std::str::from_utf8(bytes) else {
            continue;
        };
        let guess: String = guess
            .trim()
            .chars()
            .filter(|&c| !is_punctuation(c))
            .collect();
        let lower = guess.to_lowercase();
        let word = bare.to_lowercase();
        if prob < MIN_ALTERNATIVE
            || guess.is_empty()
            || guess.chars().any(char::is_whitespace)
            // A piece of the word itself, spelled in more tokens: "st" for
            // "stew".
            || word.starts_with(&lower)
            // A lone letter is a piece of some word, but for these two.
            || (guess.chars().count() == 1 && guess != "a" && guess != "I")
            || lower == text.to_lowercase()
            || out.iter().any(|a| a.text.to_lowercase() == lower)
        {
            continue;
        }
        out.push(Alternative {
            text: guess,
            score: prob.clamp(0.0, 1.0),
        });
        if out.len() == MAX_ALTERNATIVES {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tokenizer whose tokens are `vocab`, in GPT-2's byte-level spelling.
    fn table(vocab: &[&str]) -> TokenBytes {
        let decoder = byte_decoder();
        TokenBytes {
            bytes: vocab
                .iter()
                .map(|t| {
                    if t.starts_with("<|") {
                        return None;
                    }
                    t.chars()
                        .map(|c| decoder[c as usize])
                        .collect::<Option<Vec<u8>>>()
                })
                .collect(),
        }
    }

    fn scored(id: u32, prob: f32) -> Scored {
        Scored {
            id,
            prob,
            alternatives: Vec::new(),
        }
    }

    #[test]
    fn the_byte_decoder_inverts_gpt2s_encoding() {
        let d = byte_decoder();
        assert_eq!(d['Ġ' as usize], Some(b' '));
        assert_eq!(d['Ċ' as usize], Some(b'\n'));
        assert_eq!(d['a' as usize], Some(b'a'));
        assert_eq!(d.iter().flatten().count(), 256);
    }

    #[test]
    fn a_word_takes_its_weakest_token_and_skips_its_punctuation() {
        // " Ship", " the", " Ko", "koro", ".", "<|endoftext|>"
        let t = table(&["ĠShip", "Ġthe", "ĠKo", "koro", ".", "<|endoftext|>"]);
        let tokens = vec![
            scored(0, 0.99),
            scored(1, 0.98),
            scored(2, 0.6),
            scored(3, 0.4),
            scored(4, 0.1),
            scored(5, 0.9),
        ];
        let words = words("Ship the Kokoro.", &[tokens], &t).unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Ship", "the", "Kokoro."]);
        assert!((words[2].score - 0.4).abs() < 1e-6, "{:?}", words[2]);
    }

    #[test]
    fn a_word_of_punctuation_alone_takes_its_own_tokens() {
        let t = table(&["ĠWait", "Ġ-", "Ġno"]);
        let tokens = vec![scored(0, 0.9), scored(1, 0.3), scored(2, 0.8)];
        let words = words("Wait - no", &[tokens], &t).unwrap();
        assert_eq!(words[1].text, "-");
        assert!((words[1].score - 0.3).abs() < 1e-6);
    }

    #[test]
    fn windows_join_with_one_space() {
        let t = table(&["ĠHello", "Ġthere", ".", "<|endoftext|>"]);
        let a = vec![scored(0, 0.9), scored(3, 0.9)];
        let b = vec![scored(1, 0.7), scored(2, 0.9), scored(3, 0.9)];
        let words = words("Hello there.", &[a, b], &t).unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[1].text, "there.");
        assert!((words[1].score - 0.7).abs() < 1e-6);
    }

    #[test]
    fn a_character_split_across_tokens_belongs_to_both() {
        // "é" is 0xC3 0xA9: GPT-2 spells those bytes "Ã" and "©".
        let t = table(&["ĠcafÃ", "©"]);
        let tokens = vec![scored(0, 0.9), scored(1, 0.2)];
        let words = words("café", &[tokens], &t).unwrap();
        assert_eq!(words[0].text, "café");
        assert!((words[0].score - 0.2).abs() < 1e-6);
    }

    #[test]
    fn a_mismatch_with_the_transcript_sends_no_words() {
        let t = table(&["ĠHello"]);
        assert!(words("Goodbye", &[vec![scored(0, 0.9)]], &t).is_none());
    }

    #[test]
    fn unspaced_scripts_get_no_words() {
        let t = table(&["Ġ"]);
        assert!(words("你好", &[vec![scored(0, 0.9)]], &t).is_none());
    }

    #[test]
    fn alternatives_are_other_word_starts_never_the_word_itself() {
        let t = table(&[
            "ĠKo",
            "koro",
            "Ġcocoa",
            "Ġko",
            "oro",
            "ĠCorolla",
            "<|endoftext|>",
        ]);
        let first = Scored {
            id: 0,
            prob: 0.4,
            alternatives: vec![(2, 0.2), (3, 0.1), (4, 0.05), (5, 0.04), (6, 0.01)],
        };
        let tokens = vec![first, scored(1, 0.9)];
        let words = words("Kokoro", &[tokens], &t).unwrap();
        let alts: Vec<&str> = words[0]
            .alternatives
            .iter()
            .map(|a| a.text.as_str())
            .collect();
        // " ko" begins the word itself; "oro" starts no word; the end of text
        // is special.
        assert_eq!(alts, ["cocoa", "Corolla"]);
        // Too unlikely to be worth a guess.
        let words2 = super::words(
            "Kokoro",
            &[vec![
                Scored {
                    id: 0,
                    prob: 0.4,
                    alternatives: vec![(2, 0.01)],
                },
                scored(1, 0.9),
            ]],
            &t,
        )
        .unwrap();
        assert_eq!(words2[0].alternatives, Vec::new());
    }
}
