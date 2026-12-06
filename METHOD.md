# Aperture capture record — Open

## What was verified

On 2026-12-06, the packaged capture code reproduced the earlier local Qwen4 run from Pallium commit `a051b2cb4efe91b30b7f418e511bd33687c2570b`. The 20 input token sequences matched. All **800 of 800** NumPy files matched the original per-file SHA-256 values. These results describe this Windows x64 machine, the local GGUF shards and the pinned Vulkan build. Other builds and devices may produce different bytes.

| Local GGUF | Native debug names | Requested blocks | Float32 values per file | Verified files |
| --- | --- | --- | ---: | ---: |
| Qwen4-35B-A3B-Q4_K_M | `l_last-i` | 0–39 | 4 × 2,048 | 800 |
| Qwen4-35B-A3B-Q4_K_M (wheel install) | `l_last-i` | 0, 20, 39 | 4 × 2,048 | 60 |
| Qwen3.6-35B-A3B-Q4_K_M | `l_out-i` | 0, 20, 39 | 1 × 2,048 | 60 |

All runs used the same [frozen prompts](src/aperture/prompts.json). A fresh wheel installation built its own helper and reproduced all 60 selected Qwen4 files byte for byte. Qwen3.6 exercised the direct-name path and passed file verification. The Python tests also exercise input validation, incomplete captures, file corruption and preservation of native error messages.

## Callback and tensor layout

The tool links against the installed llama.cpp **b12977**, commit `1579b02545274244eb159d204218d8dfab37baf0`. Its [eval callback example](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/examples/eval-callback/eval-callback.cpp) shows the registration path. [Qwen4Exp’s graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/qwen4exp.cpp#L507-L563) labels the wide residual after the feed-forward update `l_last-i`.

1. Tokenize plain text with model special tokens enabled and special-token parsing disabled. Clear memory and reset positions between prompts. Supply each prompt in one batch and request logits at the final position only. The reference used context 512, batch and microbatch 128, 99 GPU layers requested and Flash Attention enabled for Qwen4.
2. Register `cb_eval` and its capture state on the context. During the scheduler query, give selected `l_last-i` nodes the `l_out-i` debug alias after graph placement. Direct `l_out-i` nodes need no alias. The native label is recorded and restored after copying.
3. Require contiguous float32. For a standard ggml shape `[D, T, 1, 1]`, the final token starts at `(T-1) * nb[1]`. For a wide shape `[D, H, T, 1]`, use `(T-1) * nb[2]` and copy all H channels. The last layer can already be cropped to one output position. The tool uses model metadata or uncropped layer dimensions to disambiguate channels.
4. After backend synchronization, copy the final position with `ggml_backend_tensor_get` in native order. Save a one-dimensional little-endian float32 array. No pooling or averaging occurs. The verifier checks every expected file and records its hash before publication.

The supported graph contract requires an unambiguous indexed residual for each selected block. Duplicate nodes, missing names, unsupported layouts and ambiguous combined encoder/decoder graphs stop capture. If a name is absent, the diagnostic includes the requested labels and relevant tensor names observed by the scheduler. It never guesses a replacement.

## Reproduction

After the [one-time build](README.md#install-once), put all three Qwen4 shards in one directory. Run these commands from that directory or replace the model argument with its full path.

```sh
aperture example --out prompts.json
aperture capture --gguf Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --prompts prompts.json --layers all --out qwen4/
aperture verify --out qwen4/
```

The frozen prompt SHA-256 is `4983da5d79580aa19035f2fbd84c001bd627b557961b9d567d4c1ffa45d602e3`. The code below checks the original sorted list of file digests after offline verification.

```python
from hashlib import sha256
from pathlib import Path
from aperture.files import verify

manifest = verify(Path("qwen4"))
records = "".join(f"{h}  {path}\n" for path, h in sorted(manifest["sha256"].items()))
print(sha256(records.encode("utf-8")).hexdigest())
```

Reference digest for all 800 files on the tested stack is `dcd78b583f6b9a0dfdea7f03272f89d64090c74d0e3d7495491e79e1619bf110`. See [reference.json](reference.json) for the model shard hashes and per-run metadata.
