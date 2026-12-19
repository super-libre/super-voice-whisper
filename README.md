# Super Voice — Whisper backend

[![coverage](https://img.shields.io/endpoint?url=https://super-libre.github.io/super-voice-whisper/coverage.json)](https://super-libre.github.io/super-voice-whisper/)

OpenAI's [Whisper](https://huggingface.co/openai) speech recognition models,
from `whisper-tiny` to `whisper-large` and `whisper-large-v3-turbo`, and the
English-only `.en` variants, as a subprocess backend for
[Super Voice](https://github.com/jorge-menjivar/super-voice). It runs on the
GPU through CUDA, ROCm, Vulkan or Metal, and on the CPU. It hears your
dictation context: the vocabulary and prompt
you set in Super Voice are the text Whisper hears as coming before your audio,
so it spells your terms the way you do.

On a GPU the decoder's weights are held in 4 bits (llama.cpp's Q4_K_M mix),
made from the checkpoint the first time a model loads and kept in the cache
directory after that. The encoder stays in f16. `WHISPER_WEIGHTS=dense` keeps
every weight in f16.

Each word of a transcript can come with how sure the model was of it, and the
other words it weighed: ask for them with `options.words`.

## What it is

The Super Voice daemon does not compile model inference in-tree. It discovers
backends on disk and drives each one over a `/v1` HTTP contract on a Unix
socket, or a named pipe on Windows. This is one such backend: a single Rust
binary that runs the models through
[Burn](https://github.com/tracel-ai/burn) and answers
`POST /v1/transcribe`.

On Windows the C runtime is linked into the binary, so it needs nothing
installed on Windows 10 or later.

## License

GPL-3.0-only. See `LICENSE`.
