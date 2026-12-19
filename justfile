# SPDX-License-Identifier: GPL-3.0-only
# Task runner for the standalone Whisper backend. Mirrors the recipe names used
# by the main Super Voice repo (`just check`, etc.).

# Windows has no `sh`: recipes run in cmd there.
set windows-shell := ["cmd.exe", "/c"]

# Default: build release
default: build-release

# Compiles with debug profile. Usage: just build-debug [--features cuda|metal]
build-debug *args:
    cargo build {{ args }}

# Compiles with release profile. Usage: just build-release [--features cuda|metal]
build-release *args:
    cargo build --release --locked {{ args }}

# Build, then copy the binary to the entrypoint name `backend.toml` declares, so
# this directory can be installed in Super Voice with "Install manually" > "Local
# folder". Cargo already names the artifact that, and the release workflow
# tarballs it under the same name, so a local install and a published one stage
# the same bytes under the same name. On Windows the binary is
# `super-voice-backend-whisper.exe`, which the daemon finds for the entrypoint.
#
# `build.json` goes beside it and says which of the manifest's accelerators this
# build runs on: a GPU build's GPU and the CPU, or the CPU alone. Super Voice
# reads it when the directory is installed; without it, it cannot tell, and
# keeps whichever accelerator was selected before. The staged binary names its
# own accelerators, so the two cannot disagree. A CUDA build's has no
# `cuda_major`: the binary does not know it, and the file may leave it out. The
# old file goes first, so a stage that fails leaves none.
# Usage: just stage [--no-default-features --features cuda|metal|cpu]
[unix]
stage *args: (build-release args)
    #!/usr/bin/env bash
    set -euo pipefail
    rm -f build.json
    cp target/release/super-voice-backend-whisper super-voice-backend-whisper
    built_for="$(./super-voice-backend-whisper --built-for)"
    target="$(rustc --print host-tuple)"
    mapfile -t names <<< "$built_for"
    : "${names[0]:?the staged binary named no accelerator}" "${target:?rustc named no host target}"
    if [ "${#names[@]}" -eq 1 ]; then
        accel="\"${names[0]}\""
    else
        accel="$(printf '"%s", ' "${names[@]}")"
        accel="[${accel%, }]"
    fi
    trap 'rm -f build.json' ERR
    printf '{ "target": "%s", "accel": %s }\n' "$target" "$accel" > build.json
    echo "staged super-voice-backend-whisper (${names[*]}) — install this directory in Super Voice with Install manually > Local folder"

# See the Unix `stage` above. PowerShell writes `build.json`, since cmd cannot.
[windows]
stage *args: (build-release args)
    if exist build.json del build.json
    copy /Y target\release\super-voice-backend-whisper.exe super-voice-backend-whisper.exe
    powershell -NoProfile -Command "$accel = @(.\super-voice-backend-whisper.exe --built-for | Where-Object { $_ }); if ($LASTEXITCODE -or -not $accel) { exit 1 }; $target = rustc --print host-tuple; if ($LASTEXITCODE -or -not $target) { exit 1 }; if ($accel.Count -eq 1) { $accel = $accel[0] }; [ordered]@{ target = $target; accel = $accel } | ConvertTo-Json -Compress | Set-Content -Encoding ascii build.json"
    @echo staged super-voice-backend-whisper.exe. Install this directory in Super Voice with Install manually, Local folder.

# Runs a clippy check — mirrors Super Voice's lint. There, `--all-features
# --workspace` enables no CUDA (workspace crates have no cuda feature; the GPU
# backends are out-of-tree), so the equivalent here is a default-feature (CPU)
# lint, which still covers all of whisper's own code. Run `just check
# --all-features` locally to additionally lint the candle CUDA backend (needs a
# CUDA toolkit).
check *args:
    cargo clippy --all-targets {{ args }} -- -W clippy::pedantic -D warnings -D unused_must_use

# Runs a clippy check with JSON message format (consumed by clippy-sarif in CI)
check-json: (check '--message-format=json')

# Apply rustfmt to the whole crate
fmt:
    cargo fmt --all

# Check formatting without modifying files
fmt-check:
    cargo fmt --all -- --check

# Run the test suite. Usage: just test [--verbose]
test *args:
    cargo test --locked {{ args }}

# Run doctests. Unlike the bin-only backends, this crate has a lib target, so
# `cargo test --doc` has something to run.
doctest:
    cargo test --locked --doc

# Measure code coverage (requires cargo-llvm-cov). --remap-path-prefix keeps the
# report paths relative (src/...), and tests/ is excluded so only product code
# is counted. Usage: just coverage [--html]
coverage *args:
    cargo llvm-cov --locked --remap-path-prefix --ignore-filename-regex 'tests/' {{ args }}

# Coverage for CI: write lcov.info and print a summary.
coverage-lcov:
    cargo llvm-cov --locked --remap-path-prefix --ignore-filename-regex 'tests/' --lcov --output-path lcov.info
    cargo llvm-cov report --summary-only --ignore-filename-regex 'tests/'

# Full local CI gate: format, lint, build, test, doctest
ci: fmt-check check build-release test doctest
