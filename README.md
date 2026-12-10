# Super Voice — Whisper backend

[![coverage](https://img.shields.io/endpoint?url=https://super-libre.github.io/super-voice-whisper/coverage.json)](https://super-libre.github.io/super-voice-whisper/)

OpenAI's [Whisper](https://huggingface.co/openai) speech recognition models,
from `whisper-tiny` to `whisper-large` and their English-only `.en` variants,
as a subprocess backend for
[Super Voice](https://github.com/jorge-menjivar/super-voice). It runs on Linux,
on the CPU or a CUDA GPU; on macOS, on the CPU or the GPU through Metal; and on
Windows on x86_64, on the CPU. There is no GPU build for Windows. It hears your
dictation context: the vocabulary and prompt
you set in Super Voice are the text Whisper hears as coming before your audio,
so it spells your terms the way you do.

## What it is

The Super Voice daemon does not compile model inference in-tree. It discovers
backends on disk and drives each one over a `/v1` HTTP contract on a Unix
socket, or a named pipe on Windows. This is one such backend: a single Rust
binary that runs the models through
[candle](https://github.com/huggingface/candle) and answers
`POST /v1/transcribe`.

On Windows the C runtime is linked into the binary, so it needs nothing
installed on Windows 10 or later.

## License

GPL-3.0-only. See `LICENSE`.
