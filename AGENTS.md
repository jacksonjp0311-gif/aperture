# Agent instructions for Aperture

Aperture captures residual-stream activations. It does not measure or edit.

## What to build

A local tool (C++ using llama.cpp `cb_eval`, or a thin wrapper) that:

1. Loads a local GGUF.
2. Registers a callback that returns true only for tensors named `l_out` or `l_out-N`.
3. Copies the tensor data to host memory.
4. Writes one file per (prompt, layer) containing the residual-stream activation.

## Constraints

- Stay on the llama.cpp stack. Do not switch to transformers or another runtime.
- Do not edit weights.
- Do not compute angles. That is Pallium’s job.
- Label every output Open until the files are verified against a known forward pass.

## Output format

Prefer `.npy` so Pallium’s CLI can consume the files directly.

Status remains Open until real captures exist.
