"""Split the tested Windows payload and build a SHA-bound .NET installer."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

if __package__:
    from .flow_icon import verify_icon
else:
    from flow_icon import verify_icon

VERSION = "2.4.3"
ARCHIVE = f"Flow26-Windows-x64-v{VERSION}.zip"


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# The release's launcher and artwork travel together in the embedded update.
# An old installation supplies only hash-checked runtime files and base models.
RUNTIME_FILES = {"Flow26/models/flow26n-person.onnx",
                 "Flow26/models/person-attributes.onnx", "Flow26/models/yolo26n.pt"}
RUNTIME_DIRS = ("Flow26/python/", "Flow26/gpu/")
UPDATE_FILES = {"Flow26/count_gpu.py", "Flow26/count_runtime/onnxruntime/capi/onnxruntime_providers_cuda.dll",
                "Flow26/clip_join.py", "Flow26/clip_time.py", "Flow26/track_recovery.py", "Flow26/person_motion.py", "Flow26/storage.py", "Flow26/Flow26.exe", "Flow26/windows/Flow26.ico", "Flow26/models/orientation.onnx",
                "Flow26/models/attributes-balanced.onnx", "Flow26/models/person-attributes-0238.onnx",
                "Flow26/silhouette.py", "Flow26/appearance_cues.py", "Flow26/presets/appearance-cues.json",
                "Flow26/models/parts.onnx", "Flow26/models/retail-vision.onnx",
                "Flow26/models/outline.onnx", "Flow26/presets/three-views.json",
                "Flow26/retail_head.py", "Flow26/presets/retail-head.json",
                "Flow26/licenses/Retail-NOTICE.txt", "Flow26/licenses/OpenImages-credits.txt",
                "Flow26/models/yolo26s.onnx", "Flow26/app_update.py", "Flow26/app_help.py", "Flow26/app_menu.py"}


def make_bridge(full, bridge):
    """Whitelist only runtime files in the built archive. Never inspect user folders."""
    manifest = []
    seen = set()
    with zipfile.ZipFile(bridge, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as patch:
        for item in full.infolist():
            name = item.filename
            if item.is_dir():
                continue
            if (not name.startswith("Flow26/") or name.casefold() in seen or
                    any(c in name for c in "\t\r\n") or ".." in name.split("/")):
                raise ValueError("Unexpected or duplicate payload file: " + name)
            seen.add(name.casefold())
            if name in RUNTIME_FILES or name.startswith(RUNTIME_DIRS):
                with full.open(item) as data:
                    sha = hashlib.file_digest(data, "sha256").hexdigest()
                manifest.append(f"{sha}\t{item.file_size}\t{name}\n")
            else:
                patch.writestr(name, full.read(item))
        if not all(key.casefold() in seen for key in RUNTIME_FILES | UPDATE_FILES):
            raise ValueError("Required model, launcher or icon missing")
        patch.writestr("runtime.sha256", "".join(manifest).encode("utf-8"))
    print("Verified runtime manifest:", len(manifest), "files; embedded update bytes:", bridge.stat().st_size)


def pack():
    archive = Path("Flow26-Windows-x64.zip")
    archive = archive.rename(ARCHIVE)
    dest = Path("uploads")
    dest.mkdir()
    bridge = Path("Flow26-bridge.zip")
    icon = Path("windows/Flow26.ico")
    ico = icon.read_bytes()
    with zipfile.ZipFile(archive) as z:
        if z.read("Flow26/windows/Flow26.ico") != ico:
            raise ValueError("Windows artwork does not match the release")
        verify_icon(z.read("Flow26/Flow26.exe"), ico, "Archived Flow26.exe")
        make_bridge(z, bridge)
        assert all(n.startswith("Flow26/") for n in z.namelist())
        print("Payload files:", len(z.namelist()), "longest relative path:", max(map(len, z.namelist())))
    assert 1_800_000_000 < archive.stat().st_size <= 3_600_000_000
    whole = hashlib.sha256()
    with archive.open("rb") as f:
        for suffix in (".001", ".002"):
            left = 1_800_000_000
            with (dest / (archive.name + suffix)).open("wb") as out:
                while left and (data := f.read(min(left, 8 << 20))):
                    whole.update(data)
                    out.write(data)
                    left -= len(data)
        assert not f.read(1)
    sha = whole.hexdigest()
    source = Path("windows/Installer.cs").read_text(encoding="utf-8-sig")
    assert source.count("__ZIP_SHA256__") == 1
    assert source.count("__BRIDGE_SHA256__") == 1
    source = source.replace("__ZIP_SHA256__", sha).replace("__BRIDGE_SHA256__", digest(bridge))
    Path("Generated.cs").write_text(source, encoding="utf-8-sig")
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    setup = dest / "Flow26-Setup.exe"
    subprocess.run([compiler, "/target:winexe", "/optimize+", "/reference:System.Windows.Forms.dll",
                    "/reference:System.Drawing.dll", "/reference:System.IO.Compression.dll",
                    "/reference:System.IO.Compression.FileSystem.dll", f"/resource:{bridge},Flow26.bridge",
                    f"/win32icon:{icon}", f"/out:{setup}", "Generated.cs"], check=True)
    verify_icon(setup.read_bytes(), ico, setup.name)
    bridge.unlink()
    sums = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(dest.iterdir())) + f"{sha}  {archive.name}\n"
    (dest / "SHA256SUMS.txt").write_text(sums, encoding="ascii")
    print(sums)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as outputs:
        print("setup_hash=" + digest(setup), file=outputs)
    archive.unlink()
    # Only remove the CI-generated staging tree after both parts exist.
    if os.getenv("GITHUB_ACTIONS") == "true" and Path("dist/Flow26").is_dir():
        shutil.rmtree("dist/Flow26")


if __name__ == "__main__":
    pack()
