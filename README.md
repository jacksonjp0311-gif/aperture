# Aperture

**Local residual-stream capture for GGUF models.**

Status: DRAFT  
Evidence label: Open. No capture has been demonstrated yet.

Aperture is the narrow opening that makes the residual stream visible. It loads a local GGUF through llama.cpp, registers the `cb_eval` callback, intercepts the `l_out` tensors (residual stream after each layer), and writes clean activation files. It does not measure angles. It does not edit weights. Pallium consumes the files it produces.

## Purpose

Stock `llama-server` does not expose intermediate activations. Aperture exists so that a measurement instrument (Pallium) can obtain real residual-stream vectors from the same local models already running on the machine, without switching runtimes or approximating.

## Scope

- Input: local GGUF path, prompt list, layer selection.
- Output: per-layer residual-stream activations as `.npy` (or raw float32), keyed by prompt id and layer.
- Non-goals: angular measurement, weight editing, training, claim promotion.

## Relation

- Pallium: measures angular displacement on the files Aperture writes.
- The whitepaper in Pallium defines the measurement. Aperture only supplies the activations.

## HOLD

> No capture has been run. Any result remains Open until real `l_out` tensors are written and verified.

---

*Initialized 2026-12-06.*
