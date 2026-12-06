"""Build and invoke the packaged llama.cpp callback without modifying the runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .files import digest, require

NATIVE = Path(__file__).resolve().parent / "native"
EXE = "capture.exe" if os.name == "nt" else "capture"
BUILD = "b12977"
REVISION = "1579b02545274244eb159d204218d8dfab37baf0"


def home():
    return Path(os.getenv("APERTURE_NATIVE_DIR") or Path(sys.prefix) / "share" / "aperture").resolve()


def libraries(runtime):
    names = ["llama", "ggml", "ggml-base"]
    if os.name == "nt":
        names = [s + ".dll" for s in names]
    else:
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        names = ["lib" + s + ext for s in names]
    return {s: digest(runtime / s) for s in names}


def build(source, runtime):
    source, runtime = source.resolve(strict=True), runtime.resolve(strict=True)
    hashes = libraries(runtime)
    server = runtime / ("llama-server.exe" if os.name == "nt" else "llama-server")
    if server.is_file():
        info = subprocess.run([server, "--version"], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace", check=True).stdout
        require(REVISION[:9] in info, f"expected llama.cpp {BUILD} ({REVISION[:9]}), found {info.strip()}")
    target = home()
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as temp:
        if os.name == "nt":
            shell = shutil.which("pwsh") or shutil.which("powershell")
            require(shell, "PowerShell is required for the MSVC build")
            cmd = [shell, "-NoProfile", "-NonInteractive", "-File", NATIVE / "build_capture.ps1",
                   "-Source", source, "-Runtime", runtime, "-Build", temp]
        else:
            cmd = ["sh", NATIVE / "build_capture.sh", source, runtime, temp]
        subprocess.run(cmd, check=True)
        exe = Path(temp) / EXE
        config = {"status": "Open", "runtime": str(runtime), "revision": REVISION,
                  "libraries": hashes, "source_sha256": digest(NATIVE / "capture.cpp"),
                  "executable_sha256": digest(exe)}
        settings = Path(temp) / "runtime.json"
        settings.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        exe.replace(target / EXE)
        settings.replace(target / "runtime.json")
    print(f"Open | built {target / EXE} against {runtime}")


def run_native(gguf, prompts, stage, spec, ctx, verbose):
    target = home()
    exe, config = target / EXE, target / "runtime.json"
    require(exe.is_file() and config.is_file(),
            "run aperture build --source PATH --runtime PATH in this environment first")
    settings = json.loads(config.read_text(encoding="utf-8"))
    runtime = Path(settings["runtime"])
    require(settings["revision"] == REVISION and settings["source_sha256"] == digest(NATIVE / "capture.cpp")
            and settings["executable_sha256"] == digest(exe) and settings["libraries"] == libraries(runtime),
            "helper or llama.cpp libraries changed. Run aperture build again")
    env = os.environ.copy()
    key = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    env[key] = os.pathsep.join(filter(None, [str(runtime), env.get(key)]))
    cmd = [exe, runtime, gguf, prompts, stage, spec, str(ctx)]
    # Keep full native diagnostics on failure, including exact tensor names.
    with tempfile.TemporaryFile() as log:
        result = subprocess.run(cmd, env=env, cwd=target, stderr=None if verbose else log)
        if result.returncode:
            log.seek(0)
            diagnostic = log.read().decode("utf-8", "replace").strip()
            raise ValueError(f"native callback process exited {result.returncode}\n{diagnostic}")
    return settings["libraries"]
