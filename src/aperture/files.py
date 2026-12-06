"""Open — prompt, layer and saved-vector validation."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_ids(ids):
    require(ids, "expected at least one prompt")
    seen = set()
    for name in ids:
        require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", name)
                and not re.fullmatch(r"(?i:con|prn|aux|nul|com[0-9]|lpt[0-9])", name),
                f"unsafe prompt_id {name!r}: use letters, digits, underscores or hyphens")
        require(name.lower() not in seen, f"duplicate prompt_id {name!r}")
        seen.add(name.lower())


def read_prompts(path):
    items = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(items, list), "expected a JSON array of prompts")
    out = []
    for i, item in enumerate(items, 1):
        if isinstance(item, str):
            item = {"prompt": item}
        require(isinstance(item, dict) and isinstance(item.get("prompt"), str)
                and item["prompt"].strip(), f"prompt {i} needs a nonempty 'prompt' string")
        name = item.get("prompt_id", f"p{i:02d}")
        out.append({"prompt_id": name, "prompt": item["prompt"]})
    check_ids([p["prompt_id"] for p in out])
    return out


def layer_spec(value):
    parts = [p.strip() for p in value.split(",")]
    require(parts == ["all"] or all(p in {"early", "middle", "late"}
            or re.fullmatch(r"[0-9]{1,9}", p) for p in parts),
            "use --layers all or a comma-separated list of early,middle,late and zero-based indices")
    return ",".join(parts)


def resolve(spec, count):
    if spec == "all":
        return list(range(count))
    names = {"early": 0, "middle": count // 2, "late": count - 1}
    indices = {names[p] if p in names else int(p) for p in spec.split(",")}
    require(max(indices) < count, f"requested layer outside 0..{count-1}")
    return sorted(indices)


def inspect_vectors(root: Path, manifest, *, prompts=None, spec=None):
    """Validate the Cartesian product, including unexpected files and trailing bytes."""
    require(isinstance(manifest, dict) and manifest.get("status") == "Open", "expected an Open manifest")
    for key in ("layers", "embedding", "channels"):
        require(type(manifest.get(key)) is int and manifest[key] > 0, f"invalid manifest {key}")
    selected = manifest.get("selected_layers")
    require(isinstance(selected, list) and selected
            and all(type(i) is int and 0 <= i < manifest["layers"] for i in selected)
            and sorted(set(selected)) == selected, "invalid selected_layers")
    if spec is not None:
        require(resolve(layer_spec(spec), manifest["layers"]) == selected,
                "selected_layers disagree with the requested layers")
    rows = manifest.get("prompts")
    require(isinstance(rows, list) and all(isinstance(p, dict) for p in rows), "invalid manifest prompts")
    ids = [p.get("prompt_id") for p in rows]
    check_ids(ids)
    if prompts is not None:
        require(ids == [p["prompt_id"] for p in prompts], "captured prompt IDs differ from input")
    expected = {f"{name}/l_out-{i}.npy" for name in ids for i in selected}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.suffix.lower() == ".npy" and p.is_file()}
    if expected != actual:
        raise ValueError(f"expected {len(expected)} .npy files, found {len(actual)}. "
                         f"Missing {sorted(expected-actual)[:3]}, unexpected {sorted(actual-expected)[:3]}")
    shape = (manifest["embedding"] * manifest["channels"],)
    hashes = {}
    for name in sorted(expected):
        path = root / name
        require(not path.is_symlink() and not path.parent.is_symlink(), f"unexpected symlink: {name}")
        try:
            with path.open("rb") as stream:
                x = np.load(stream, allow_pickle=False)
                require(isinstance(x, np.ndarray) and x.shape == shape, f"expected shape {shape}")
                require(x.dtype == np.dtype("<f4") and x.flags.c_contiguous and x.strides == (4,),
                        "expected contiguous little-endian float32")
                require(not stream.read(1), "trailing bytes after array")
                require(np.isfinite(x).all(), "non-finite residual")
        except (OSError, ValueError, EOFError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        hashes[name] = digest(path)
    return hashes


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    require(isinstance(manifest, dict) and isinstance(manifest.get("layer_spec"), str),
            "expected an Aperture capture manifest")
    hashes = inspect_vectors(root, manifest, spec=manifest["layer_spec"])
    saved = manifest.get("sha256")
    require(isinstance(saved, dict) and hashes.keys() == saved.keys(), "missing or unexpected SHA-256 entries")
    for name, value in hashes.items():
        require(value == saved[name], f"{name}: SHA-256 mismatch")
    return manifest
