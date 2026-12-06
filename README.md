# Aperture

**Open** · Local GGUF residual capture for llama.cpp

Aperture saves the final prompt token’s full residual after each requested layer. Each file is a contiguous float32 NumPy vector. [Pallium](https://github.com/jacksonjp0311-gif/pallium) consumes these files separately. Aperture only captures and verifies them.

```sh
aperture capture --gguf PATH --prompts prompts.json --layers early,middle,late --out activations/
aperture verify --out activations/
```

## Install once

Use Python 3.10 or later in an activated virtual environment. Install from this repository with `python -m pip install .` or install the supplied wheel. The wheel includes the C++ source, build scripts and frozen prompts. Supply your own local GGUF and matching **llama.cpp b12977** shared libraries.

1. On Windows x64, install Git, PowerShell and Visual Studio 2022 Build Tools with the C++ desktop workload and Windows SDK. On Linux or macOS, use Git, a C++17 compiler and a POSIX shell. The Windows build was exercised on the reference machine. The Unix build path is untested.
2. Obtain the matching headers and build the helper. Replace `RUNTIME_DIR` with the directory containing `llama.dll`, `ggml.dll`, `ggml-base.dll` and backend DLLs, or the corresponding unversioned Unix shared libraries.

```sh
git clone --depth 1 --branch b12977 https://github.com/ggml-org/llama.cpp.git llama.cpp
aperture build --source llama.cpp --runtime RUNTIME_DIR
```

Use the same environment for capture. The helper and configuration live under `<sys.prefix>/share/aperture`. To change that directory, set `APERTURE_NATIVE_DIR` before both build and capture. Rebuild after changing the runtime or native source. The build uses the installed libraries directly. When a server executable is present, its reported revision must match the pinned headers.

Aperture loads the model in its own process. No server is needed. If the model is already loaded elsewhere, allow memory for a separate context and weights. For split GGUFs, pass the first shard with the others alongside it.

## Prompts and layers

Use a UTF-8 JSON array. Strings get IDs `p01`, `p02` and so on. Named records allow stable IDs.

```json
[
  {"prompt_id": "city", "prompt": "What is the capital of Kenya?"},
  {"prompt_id": "sky", "prompt": "Describe a clear night sky."}
]
```

IDs must be unique ignoring case. Use up to 100 ASCII letters, digits, underscores or hyphens and avoid reserved device names. Each prompt runs independently as plain text with the model’s standard special-token policy. There is no chat template or generation. The default context is 512 tokens. Raise `--ctx` for longer prompts. Aperture rejects overlength inputs without truncation.

| Selection | Meaning for a model with N blocks | Example for N = 40 |
| --- | --- | --- |
| `early,middle,late` (default) | 0, floor(N / 2), N − 1 | 0, 20, 39 |
| `0,1,late` | Explicit zero-based indices and aliases | 0, 1, 39 |
| `all` | Every block | 0 through 39 |

Repeated indices are deduplicated. Out-of-range indices fail.

## Reproduce the 20-prompt run

Replace `QWEN4_FIRST_SHARD` with the first local shard of Qwen4-35B-A3B-Q4_K_M. Use a new or empty destination.

```sh
aperture example --out prompts.json
aperture capture --gguf QWEN4_FIRST_SHARD --prompts prompts.json --layers all --out qwen4/
aperture verify --out qwen4/
```

The reference run produced 800 files under `qwen4/<prompt_id>/l_out-<index>.npy`. Each holds 8,192 values, preserving four channels of width 2,048 in native order. See the [verified method and reproduction record](METHOD.md).

## Output and failures

The `cb_eval` callback accepts indexed `l_out-i` tensors and gives native `l_last-i` tensors the same debug alias during copying. It supports standard and wide residuals with unambiguous token axes. It never substitutes a different graph node. If the requested name is missing or incompatible, capture exits with a diagnostic. Use `--verbose` for live llama.cpp logs.

Capture checks the exact prompt/layer file set, dimensions, contiguous little-endian float32 layout and finite values before publishing the directory. `manifest.json` records **Open**, token IDs, native names, dimensions, runtime hashes and each file’s SHA-256. Treat the manifest as prompt data. Offline verification repeats the checks and compares digests. It needs neither the model nor the native build.

Run the Python tests from the installed checkout with `python -m unittest discover -s tests -v`.
