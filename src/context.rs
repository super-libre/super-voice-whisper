// SPDX-License-Identifier: GPL-3.0-only
//! The user's dictation context, as the prompt Whisper is conditioned on.
//!
//! Each model in the manifest declares `accepts_context = true`, so the daemon
//! hands it the dictation context in force on every `/v1` request, as two JSON
//! headers: `x-voice-prompt`, a string saying what the user is dictating,
//! and `x-voice-vocabulary`, an array of terms spelled the way the user wants
//! them. Each is left out when its half is empty. A Super STT daemon sends the
//! same headers as `x-stt-prompt` and `x-stt-vocabulary`; a Super Voice daemon
//! sends both spellings.
//!
//! Whisper takes such text as the transcript that came before the audio: the
//! `<|startofprev|>` tokens OpenAI's decoder fills with a caller's
//! `initial_prompt`. It follows the spellings and style of that text rather
//! than instructions in it, so OpenAI's guide prompts it with a list of names.
//! The two halves therefore fold into one text: the terms joined with commas,
//! then the prompt, the shape the OpenAI backend sends `whisper-1`.
//!
//! The terms come first because they are the half Whisper can use most
//! directly, and [`fit`] keeps the start of a context too long for the budget.
//! It cuts such a context after its last full sentence: Whisper finishes a
//! sentence its prompt leaves open, and those words would open the transcript.
//! For the same reason [`close`] ends what is kept as a finished sentence.

use std::borrow::Cow;

use anyhow::{Result, anyhow};
use axum::http::HeaderMap;
use tokenizers::Tokenizer;

/// The prompt's header, then its Super STT spelling.
const PROMPT: [&str; 2] = ["x-voice-prompt", "x-stt-prompt"];
/// The vocabulary's header, then its Super STT spelling.
const VOCABULARY: [&str; 2] = ["x-voice-vocabulary", "x-stt-vocabulary"];

/// The context the request carries, folded into one text (see [`fold`]).
/// Empty when the request carries none.
///
/// A header that does not decode is logged and left out rather than failing
/// the request: a malformed context is the daemon's bug, and the user's audio
/// should still be transcribed.
#[must_use]
pub fn from_headers(headers: &HeaderMap) -> String {
    let prompt: Option<String> = decode(headers, PROMPT);
    let terms: Vec<String> = decode(headers, VOCABULARY).unwrap_or_default();
    fold(prompt.as_deref(), &terms)
}

/// The first of `names` the request carries, decoded from its JSON.
fn decode<T: serde::de::DeserializeOwned>(headers: &HeaderMap, names: [&str; 2]) -> Option<T> {
    let (name, value) = names
        .iter()
        .find_map(|&name| headers.get(name).map(|value| (name, value)))?;
    match value
        .to_str()
        .map_err(|e| e.to_string())
        .and_then(|raw| serde_json::from_str(raw).map_err(|e| e.to_string()))
    {
        Ok(decoded) => Some(decoded),
        Err(e) => {
            log::warn!("ignoring the {name} header, which does not decode: {e}");
            None
        }
    }
}

/// The terms joined with commas, then a period and the prompt. Blank terms
/// and a blank prompt are left out, so no context at all is the empty string.
#[must_use]
pub fn fold(prompt: Option<&str>, terms: &[String]) -> String {
    let terms: Vec<&str> = terms
        .iter()
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .collect();
    let prompt = prompt.map(str::trim).filter(|p| !p.is_empty());
    let mut parts = Vec::with_capacity(2);
    if !terms.is_empty() {
        parts.push(terms.join(", "));
    }
    if let Some(prompt) = prompt {
        parts.push(prompt.to_string());
    }
    parts.join(". ")
}

/// `context`, trimmed, and cut to about `max_tokens` tokens if it runs longer:
/// the start of it is kept, which [`fold`] fills with the terms. The cut goes
/// back to the end of the last full sentence before the limit (see
/// [`last_sentence`]), and where none ends there, to the last whitespace, so
/// that a term or a word is kept whole or not at all.
///
/// A prompt cut mid-sentence makes Whisper finish that sentence before it
/// transcribes the audio: whisper-tiny began a transcript with "kernel cache.",
/// the words that followed the cut in its context.
///
/// About, because the caller tokenizes the kept text again with the leading
/// space Whisper's prompts carry; it truncates to the limit after that.
///
/// # Errors
/// If the tokenizer fails on the context.
pub fn fit<'a>(tokenizer: &Tokenizer, context: &'a str, max_tokens: usize) -> Result<&'a str> {
    let context = context.trim();
    let encoding = tokenizer
        .encode(context, false)
        .map_err(|e| anyhow!("tokenizing the dictation context: {e}"))?;
    let offsets = encoding.get_offsets();
    let Some(&(first_dropped, _)) = offsets.get(max_tokens) else {
        return Ok(context);
    };
    let kept = last_sentence(cut_before(context, first_dropped));
    log::info!(
        "the dictation context is {} tokens, over the {max_tokens} Whisper is prompted with; \
         keeping its first {} of {} characters",
        offsets.len(),
        kept.chars().count(),
        context.chars().count(),
    );
    Ok(kept)
}

/// `text` up to byte `end`, cut back to the last whitespace before it when
/// there is one, and trimmed. A text with no whitespace before `end`, as
/// Chinese or Japanese is written, is cut at `end` itself.
fn cut_before(text: &str, end: usize) -> &str {
    let mut end = end.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let head = &text[..end];
    let at_space = text[end..].starts_with(char::is_whitespace);
    let head = match head.rfind(char::is_whitespace) {
        Some(space) if !at_space => &head[..space],
        _ => head,
    };
    head.trim_end()
}

/// `text` up to the end of its last full sentence: through a `.`, `?` or `!`
/// that whitespace or the end of `text` follows, or a `。`, `？` or `！`, or up to
/// a line break. All of `text` when no sentence ends in it.
fn last_sentence(text: &str) -> &str {
    let mut end = None;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let followed_by_space = chars.peek().is_none_or(|&(_, next)| next.is_whitespace());
        let ends = match c {
            '\n' => Some(at),
            '.' | '?' | '!' => followed_by_space.then_some(at + 1),
            '\u{3002}' | '\u{ff1f}' | '\u{ff01}' => Some(at + c.len_utf8()),
            _ => None,
        };
        end = ends.or(end);
    }
    match end.map(|end| text[..end].trim_end()) {
        Some(head) if !head.is_empty() => head,
        _ => text,
    }
}

/// `text` as a finished sentence: as it is when it ends one, with a `.`, `?`,
/// `!` or `…`, or their Chinese and Japanese forms, before any closing quote
/// or bracket. Otherwise the comma, semicolon or colon it trails off with is
/// dropped and a period added, `。` after Chinese or Japanese. Empty when
/// `text` holds nothing but such punctuation.
///
/// Whisper goes on with a prompt that stops mid-sentence, as it does with a
/// cut one (see [`fit`]): given a prompt with no period, or the terms alone,
/// which [`fold`] joins with commas, whisper-tiny and whisper-base wrote the
/// prompt's next words, or one term over and over, in place of what was said.
#[must_use]
pub fn close(text: &str) -> Cow<'_, str> {
    const CLOSERS: [char; 9] = [
        '"', '\'', ')', ']', '\u{201d}', '\u{2019}', '\u{300d}', '\u{300f}', '\u{ff09}',
    ];
    const ENDS: [char; 8] = [
        '.', '?', '!', '\u{2026}', '\u{3002}', '\u{ff0e}', '\u{ff1f}', '\u{ff01}',
    ];
    let text = text.trim_end();
    if text.trim_end_matches(CLOSERS).ends_with(ENDS) {
        return Cow::Borrowed(text);
    }
    let open = text.trim_end_matches(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | ';' | ':' | '\u{3001}' | '\u{ff0c}' | '\u{ff1b}' | '\u{ff1a}'
            )
    });
    let Some(last) = open.chars().last() else {
        return Cow::Borrowed("");
    };
    let mark = if is_cjk(last) { '\u{3002}' } else { '.' };
    Cow::Owned(format!("{open}{mark}"))
}

/// Whether `c` is written in Chinese or Japanese, which end a sentence with
/// `。`: a kana, an ideograph or a full-width form.
fn is_cjk(c: char) -> bool {
    matches!(
        c,
        '\u{3040}'..='\u{30ff}'
            | '\u{3400}'..='\u{4dbf}'
            | '\u{4e00}'..='\u{9fff}'
            | '\u{f900}'..='\u{faff}'
            | '\u{ff00}'..='\u{ffef}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for &(name, value) in pairs {
            map.insert(name, value.parse().unwrap());
        }
        map
    }

    #[test]
    fn no_context_is_empty() {
        assert_eq!(from_headers(&HeaderMap::new()), "");
        assert_eq!(fold(Some("  "), &[" ".into(), String::new()]), "");
    }

    #[test]
    fn the_terms_lead_joined_with_commas_then_the_prompt() {
        let map = headers(&[
            (
                "x-voice-prompt",
                r#""An email to my team about the release.""#,
            ),
            ("x-voice-vocabulary", r#"["Super Voice", " ", "Qwen"]"#),
        ]);
        assert_eq!(
            from_headers(&map),
            "Super Voice, Qwen. An email to my team about the release."
        );
    }

    #[test]
    fn either_half_stands_alone() {
        // The daemon escapes a header to ASCII; the JSON decode undoes it.
        let prompt = headers(&[("x-voice-prompt", r#""Notas de la reuni\u00f3n""#)]);
        assert_eq!(from_headers(&prompt), "Notas de la reuni\u{f3}n");
        let vocabulary = headers(&[("x-voice-vocabulary", r#"["CubeCL", "Burn"]"#)]);
        assert_eq!(from_headers(&vocabulary), "CubeCL, Burn");
    }

    /// A Super STT daemon sends only the old names; a Super Voice one sends
    /// both, with the same values, and the new name is the one read.
    #[test]
    fn the_super_stt_names_are_read_when_the_new_ones_are_absent() {
        let old = headers(&[
            ("x-stt-prompt", r#""Notes""#),
            ("x-stt-vocabulary", r#"["Kokoro"]"#),
        ]);
        assert_eq!(from_headers(&old), "Kokoro. Notes");
        let both = headers(&[("x-voice-prompt", r#""New""#), ("x-stt-prompt", r#""Old""#)]);
        assert_eq!(from_headers(&both), "New");
    }

    /// A header that does not decode costs its half of the context, not the
    /// request.
    #[test]
    fn an_undecodable_half_is_left_out() {
        let map = headers(&[
            ("x-voice-prompt", "not json"),
            ("x-voice-vocabulary", r#"["Burn"]"#),
        ]);
        assert_eq!(from_headers(&map), "Burn");
    }

    #[test]
    fn a_cut_keeps_whole_words() {
        let text = "Siobhan, Niamh, Qwen. Notes";
        // A cut inside `Niamh` goes back to the space before it, and the
        // trailing comma is kept with the term before.
        assert_eq!(cut_before(text, 12), "Siobhan,");
        // A cut right at a space keeps everything before it.
        assert_eq!(cut_before(text, 8), "Siobhan,");
        // Text with no space before the cut is cut where it is.
        assert_eq!(
            cut_before("\u{4f60}\u{597d}\u{4e16}\u{754c}", 6),
            "\u{4f60}\u{597d}"
        );
        // A cut inside a multi-byte character moves back to its start.
        assert_eq!(cut_before("\u{4f60}\u{597d}", 4), "\u{4f60}");
    }

    #[test]
    fn a_cut_goes_back_to_the_last_full_sentence() {
        let text = "Burn, Qwen. A note. Is it ready? Yes! The kernel cache and the";
        assert_eq!(last_sentence(text), "Burn, Qwen. A note. Is it ready? Yes!");
        // A line break ends a sentence too, and the break is not kept.
        assert_eq!(last_sentence("Notes\nThe kernel cache and"), "Notes");
        // A text that ends a sentence is kept whole.
        assert_eq!(
            last_sentence("A note. Another one."),
            "A note. Another one."
        );
        // A period inside a word, as in a version or a file name, ends nothing.
        assert_eq!(
            last_sentence("Burn 0.23 and main.rs then"),
            "Burn 0.23 and main.rs then"
        );
        // Chinese and Japanese end a sentence with no space after it.
        assert_eq!(
            last_sentence("\u{4f60}\u{597d}\u{3002}\u{4e16}\u{754c}"),
            "\u{4f60}\u{597d}\u{3002}"
        );
    }

    /// With no sentence end before the limit, the cut stays at a word.
    #[test]
    fn a_cut_with_no_sentence_end_keeps_whole_words() {
        let text = "Siobhan, Niamh, Qwen and the";
        assert_eq!(last_sentence(cut_before(text, 12)), "Siobhan,");
        assert_eq!(last_sentence("\nNotes"), "\nNotes");
    }

    #[test]
    fn a_context_ends_as_a_finished_sentence() {
        // One that ends a sentence is kept as it is.
        assert_eq!(close("A note. Is it ready? "), "A note. Is it ready?");
        assert_eq!(close("He said \"it is done.\""), "He said \"it is done.\"");
        assert_eq!(close("Wait\u{2026}"), "Wait\u{2026}");
        // A prompt with no period gets one.
        assert_eq!(close("Notes about the release"), "Notes about the release.");
        assert_eq!(close("Burn 0.23 and main.rs"), "Burn 0.23 and main.rs.");
        // The terms alone, whole or cut after a comma, end with a period.
        assert_eq!(close("CubeCL, Burn"), "CubeCL, Burn.");
        assert_eq!(
            close(last_sentence(cut_before("Siobhan, Niamh, Qwen", 12))),
            "Siobhan."
        );
        assert_eq!(close("Agenda:"), "Agenda.");
        // Chinese and Japanese end with their own full stop.
        assert_eq!(close("\u{4f60}\u{597d}"), "\u{4f60}\u{597d}\u{3002}");
        assert_eq!(
            close("\u{4f60}\u{597d}\u{ff0c}"),
            "\u{4f60}\u{597d}\u{3002}"
        );
        assert_eq!(
            close("\u{4f60}\u{597d}\u{3002}"),
            "\u{4f60}\u{597d}\u{3002}"
        );
        // Nothing but punctuation closes to nothing.
        assert_eq!(close(", "), "");
        assert_eq!(close(""), "");
    }

    /// whisper-tiny's tokenizer, downloaded from Hugging Face the first time
    /// into the folder the ignored tests in `tests/transcribe_e2e.rs` keep
    /// whisper-tiny in.
    fn whisper_tiny_tokenizer() -> Tokenizer {
        let dir = dirs::cache_dir()
            .expect("cache dir")
            .join("super-voice-whisper-test/models/whisper-tiny");
        let path = dir.join("tokenizer.json");
        if !path.metadata().is_ok_and(|m| m.len() > 0) {
            std::fs::create_dir_all(&dir).unwrap();
            let url = "https://huggingface.co/openai/whisper-tiny/resolve/main/tokenizer.json";
            eprintln!("downloading {url}");
            let bytes = reqwest::blocking::get(url)
                .and_then(reqwest::blocking::Response::error_for_status)
                .and_then(reqwest::blocking::Response::bytes)
                .unwrap();
            // The end-to-end tests may download it at once; the last rename
            // wins with the same bytes.
            let tmp = dir.join(format!(".tokenizer.json.{}.tmp", std::process::id()));
            std::fs::write(&tmp, bytes).unwrap();
            std::fs::rename(&tmp, &path).unwrap();
        }
        Tokenizer::from_file(&path).unwrap()
    }

    /// A context past Whisper's budget is cut at a whole term, keeping its
    /// start, and closed; what is kept fits the 223 tokens the previous text
    /// may take, cut with two to spare as the decoder cuts it.
    #[test]
    #[ignore = "pulls whisper-tiny's tokenizer from Hugging Face"]
    fn a_long_context_is_cut_to_whole_terms_within_the_budget() {
        let tokenizer = whisper_tiny_tokenizer();
        let terms: Vec<String> = (0..300).map(|i| format!("Term{i}")).collect();
        let context = fold(Some("Notes."), &terms);

        let kept = close(fit(&tokenizer, &context, 221).unwrap());
        assert!(
            kept.starts_with("Term0, Term1,"),
            "the start is kept: {kept:?}"
        );
        let last = kept.strip_suffix('.').unwrap().rsplit(", ").next().unwrap();
        assert!(terms.iter().any(|t| t == last), "{last:?} is a whole term");
        let tokens = tokenizer.encode(format!(" {kept}"), false).unwrap();
        assert!(tokens.len() <= 223, "{} tokens", tokens.len());
    }
}
