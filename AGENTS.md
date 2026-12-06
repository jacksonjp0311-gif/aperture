# Aperture agent instructions — Open

Read [README.md](README.md) and [METHOD.md](METHOD.md) before changing capture behavior. Keep the evidence label **Open**, including after file verification.

- Keep the local llama.cpp `cb_eval` method. Accept indexed `l_out-i` directly and alias only the matching native `l_last-i` debug label. Preserve layer indices, prompt text, token order and all residual channels at the final position.
- Use one independent prefill per prompt. Do not generate, pool, average, convert precision, approximate missing tensors or select alternative graph nodes. Stop with the actual node name, shape or runtime error on an unsupported graph.
- Keep model weights and the installed runtime unchanged. No inference framework substitutions, measurement, training or editing code belongs here. Pallium consumes the saved arrays separately.
- Maintain one contiguous float32 `.npy` file per requested prompt and layer. Check the full file set, shape, dtype, finite values and hashes. Do not overwrite a populated destination or publish a partial run.
- Keep local models, activation files, compiled binaries and machine-specific paths out of Git. The packaged prompt fixture is frozen. Preserve its contents and LF line endings.
- Run `python -m unittest discover -s tests -v` in an installed environment. After native changes, rebuild and check real GGUF output against the reference when available. Distinguish fixture tests from actual captures and document any untested platform.
