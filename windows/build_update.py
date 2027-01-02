"""Build the Windows 2.4 installer using the verified 2.3.3 runtime manifest.

Run from a Git checkout after preparing the alternate ONNX exports, e.g.
python windows/build_update.py --base Flow26-Setup-2.3.3.exe --output dist/Flow26-Setup.exe
The ordinary full Windows release still uses pack_release.py.
"""

import argparse
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

if __package__:
    from .flow_icon import verify_icon
    from .count_runtime import runtime_files
else:
    from flow_icon import verify_icon
    from count_runtime import runtime_files

ROOT = Path(__file__).resolve().parents[1]
SETUP_SHA = "ba0245b60af01e0cd7e43602a5387ebcabc00b5539f414704810023bdabbbb9b"
ZIP_SHA = "9bad0dd5375e5af73cf588f26fbc849f9d4aa38bd356617e5ff049b4dcd3dfeb"
BRIDGE_SHA = "fb83ac9b7c3b4048acdf52746102ba4796a69b004c19c84a4ad65ccd6f5c8944"
# Only these members are carried forward, never old application or user files.
KEEP = {"Flow26/Flow26.exe", "Flow26/models/orientation.onnx",
        "Flow26/models/AGPL-3.0.txt", "runtime.sha256"}
MODELS = ("models/outline.onnx", "models/retail-vision.onnx", "models/parts.onnx", "models/yolo26s.onnx", "models/person-attributes-0238.onnx")
ADDITIONS = {"count_gpu.py", "windows/count_runtime.py", "clip_join.py", "clip_time.py", "track_recovery.py", "person_motion.py", "presets/three-views.json", "windows/fit_views.py", "retail_head.py", "presets/retail-head.json", "windows/fit_retail.py",
             "licenses/Retail-NOTICE.txt", "licenses/OpenImages-credits.txt",
             "silhouette.py", "appearance_cues.py", "presets/appearance-cues.json",
             "windows/fit_cues.py", "licenses/MediaPipe-NOTICE.txt",
             "app_help.py", "learning_ui.py", "prepare_alternates.py", "windows/build_update.py",
             "app_update.py", "app_menu.py", "balanced_attributes.py", "licenses/PA100K.txt",
             "windows/train_balanced.py", "windows/sample_pa100k.py", "presets/appearance-balanced.json"}
BALANCED = "models/attributes-balanced.onnx"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def base_payload(setup):
    raw = setup.read_bytes()
    if sha(raw) != SETUP_SHA or ZIP_SHA.encode("utf-16le") not in raw:
        raise ValueError("Expected the official Flow26 2.3.3 setup from GitHub Releases")
    # The .NET managed resource starts with a four-byte little-endian byte count.
    start = raw.index(b"PK\x03\x04")
    data = raw[start:start + int.from_bytes(raw[start-4:start], "little")]
    if sha(data) != BRIDGE_SHA or BRIDGE_SHA.encode("utf-16le") not in raw:
        raise ValueError("Incorrect 2.3.3 managed update resource")
    with zipfile.ZipFile(io.BytesIO(data)) as prior:
        if prior.testzip():
            raise ValueError("Corrupt 2.3.3 update resource")
        sources = {name.removeprefix("Flow26/") for name in prior.namelist() if name not in KEEP}
        return sources, {name: prior.read(name) for name in KEEP}


def project_file(name):
    path = ROOT / name
    if path.resolve() != path or not path.is_file():
        raise ValueError("Missing or redirected release input: " + name)
    data = path.read_bytes()
    if name.endswith(".py"):
        compile(data, name, "exec")
    return data


def make_payload(base, output):
    sources, kept = base_payload(base)
    names = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                    cwd=ROOT).decode("utf-8").split("\0")
    sources |= ADDITIONS
    sources.update(name for name in names if Path(name).parent == Path("tests")
                   and name.startswith("tests/test_") and name.endswith(".py"))
    models = [*MODELS, BALANCED]
    missing = sources - set(names)
    if missing:
        raise ValueError("Missing release sources: " + repr(sorted(missing)))
    extra = {name for name in names if name.endswith(".py") and "/" not in name} - sources
    if extra:
        raise ValueError("Review these unlisted modules before packaging: " + repr(sorted(extra)))
    ico = project_file("windows/Flow26.ico")
    verify_icon(kept["Flow26/Flow26.exe"], ico, "Original launcher")
    with zipfile.ZipFile(output, "x") as new:
        def add(name, data):
            entry = zipfile.ZipInfo(name, (2027, 1, 1, 0, 0, 0))
            new.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        for name in sorted(kept):
            add(name, kept[name])
        for name in sorted(sources):
            add("Flow26/" + name, project_file(name))
        for name, data in runtime_files():
            add("Flow26/" + name, data)
        for name in models:
            data = project_file(name)
            if not data:
                raise ValueError("Empty ONNX export: " + name)
            print(name, sha(data))
            add("Flow26/" + name, data)
    with zipfile.ZipFile(output) as z:
        if z.testzip() or z.read("runtime.sha256") != kept["runtime.sha256"]:
            raise ValueError("Invalid update archive")
        print(len(z.namelist()), "update entries;", len(kept["runtime.sha256"].splitlines()), "runtime files")


def compile_setup(compiler, bridge, setup, *, archive_sha=ZIP_SHA, update=True):
    source = project_file("windows/Installer.cs").decode("utf-8-sig")
    data = bridge.read_bytes()
    for token, replacement in (("__ZIP_SHA256__", archive_sha), ("__BRIDGE_SHA256__", sha(data))):
        if source.count(token) != 1:
            raise ValueError("Missing or duplicate compiler token " + token)
        source = source.replace(token, replacement)
    generated = bridge.with_name("Generated.cs")
    generated.write_text(source, encoding="utf-8-sig")
    args = ["-target:winexe", "-optimize+", "-reference:System.Windows.Forms.dll",
            "-reference:System.Drawing.dll", "-reference:System.IO.Compression.dll",
            "-reference:System.IO.Compression.FileSystem.dll",
            f"-resource:{bridge},Flow26.bridge", f"-win32icon:{ROOT / 'windows/Flow26.ico'}",
            f"-out:{setup}", str(generated)]
    if update:
        args.insert(0, "-define:RUNTIME_233")
    subprocess.run([*compiler, *args], check=True)
    exe = setup.read_bytes()
    verify_icon(exe, project_file("windows/Flow26.ico"), setup.name)
    if (data not in exe or sha(data).encode("utf-16le") not in exe
            or archive_sha.encode("utf-16le") not in exe):
        raise ValueError("Compiled installer is missing the verified resource or its hashes")
    print("Embedded SHA-256", sha(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Official Flow26 2.3.3 setup")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/Flow26-Setup.exe")
    parser.add_argument("--mono", help="Optional Mono runtime or wrapper for a local compiler")
    parser.add_argument("--mcs", help="Path to mcs.exe when using a specific Mono runtime")
    options = parser.parse_args()
    if bool(options.mono) != bool(options.mcs):
        parser.error("--mono and --mcs should be specified together")
    if options.mono:
        compiler = [options.mono, options.mcs]
    elif os.name == "nt":
        compiler = [Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"]
    else:
        compiler = [shutil.which("mcs") or "mcs"]
    output = options.output.absolute()
    if output.exists() or output.is_symlink() or output.suffix.lower() != ".exe":
        parser.error("Use a new .exe output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        exe = Path(folder) / output.name
        bridge = Path(folder) / "Flow26.bridge.zip"
        make_payload(options.base, bridge)
        compile_setup(compiler, bridge, exe)
        with exe.open("rb") as src, output.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    print(sha(output.read_bytes()), output)


if __name__ == "__main__":
    main()
