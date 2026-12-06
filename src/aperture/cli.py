"""Aperture | Open. Capture and verify local GGUF residuals."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from . import runtime
from .files import inspect_vectors, layer_spec, read_prompts, require, verify


def report(root, manifest):
    n = len(manifest["sha256"])
    width = manifest["embedding"] * manifest["channels"]
    print(f"Open | verified {n} .npy files in {root} | "
          f"{len(manifest['prompts'])} prompts x {len(manifest['selected_layers'])} layers "
          f"| contiguous float32 [{width}]")


def capture(args):
    spec = layer_spec(args.layers)
    require(512 <= args.ctx <= 2147483647, "--ctx must be between 512 and 2147483647")
    model = args.gguf.resolve(strict=True)
    require(model.is_file(), f"expected a local GGUF file: {model}")
    with model.open("rb") as f:
        require(f.read(4) == b"GGUF", f"missing GGUF header: {model}")
    prompts = read_prompts(args.prompts)
    out = args.out.absolute()
    require(not out.is_symlink() and (not out.exists() or (out.is_dir() and not any(out.iterdir()))),
            f"choose a new or empty output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aperture-", dir=out.parent) as tmp:
        stage = Path(tmp) / "capture"
        source = Path(tmp) / "input.json"
        payload = json.dumps(prompts, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        source.write_bytes(payload)
        libraries = runtime.run_native(model, source, stage, spec, args.ctx, args.verbose)
        path = stage / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        hashes = inspect_vectors(stage, manifest, prompts=prompts, spec=spec)
        manifest.update(layer_spec=spec, sha256=hashes, build=runtime.BUILD,
                        llama_cpp_revision=runtime.REVISION, library_sha256=libraries,
                        normalized_prompts_sha256=hashlib.sha256(payload).hexdigest())
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Publish only verified sets. rmdir never removes a populated directory.
        if out.exists():
            out.rmdir()
        stage.rename(out)
    report(out, manifest)


def parser():
    p = argparse.ArgumentParser(prog="aperture", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="build the local b12977 callback helper once")
    b.add_argument("--source", type=Path, required=True, help="llama.cpp Git checkout at b12977")
    b.add_argument("--runtime", type=Path, required=True, help="matching llama.cpp shared library directory")
    c = commands.add_parser("capture", help="capture final-token residuals and verify them")
    c.add_argument("--gguf", required=True, type=Path, help="local model or first GGUF shard")
    c.add_argument("--prompts", required=True, type=Path, help="UTF-8 JSON list of strings or prompt records")
    c.add_argument("--layers", default="early,middle,late", help="all, or comma-separated 0-based indices / early,middle,late")
    c.add_argument("--out", type=Path, required=True, help="new or empty directory")
    c.add_argument("--ctx", type=int, default=512, help="context size in tokens (default 512, no truncation)")
    c.add_argument("--verbose", action="store_true", help="stream llama.cpp diagnostics")
    v = commands.add_parser("verify", help="recheck the manifest, arrays and checksums offline")
    v.add_argument("--out", type=Path, required=True)
    e = commands.add_parser("example", help="export the frozen 20-prompt JSON list")
    e.add_argument("--out", type=Path, help="new file (defaults to stdout)")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "build":
            runtime.build(args.source, args.runtime)
        elif args.command == "capture":
            capture(args)
        elif args.command == "verify":
            report(args.out, verify(args.out))
        else:
            data = Path(__file__).with_name("prompts.json").read_bytes()
            if args.out:
                with args.out.open("xb") as f:
                    f.write(data)
                print(f"Open | wrote {args.out}")
            else:
                sys.stdout.buffer.write(data)
        return 0
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Aperture [Open]: {exc}", file=sys.stderr)
        return 1
