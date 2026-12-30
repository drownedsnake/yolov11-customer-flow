"""Refresh tracked files and the launcher icon in the verified 2.2.1 runtime."""
import hashlib
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

if __package__:
    from .flow_icon import embed_launcher
else:
    from flow_icon import embed_launcher

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "Flow26-Windows-x64.zip"
BASE = "https://github.com/drownedsnake/yolov11-customer-flow/releases/download/flow26-v2.2.1/"
SOURCE_SHA256 = "9da5320fb6a401df608a6c59e2c72d5b344f56c9857d779a6e3acf9e86fcb262"
RUNTIME = ("Flow26/python/", "Flow26/gpu/", "Flow26/models/", "Flow26/Flow26.exe")


def download(target):
    """Assemble the two volumes without keeping a second full copy on disk."""
    sha = hashlib.sha256()
    with target.open("xb") as stream:
        for part in ("001", "002"):
            url = BASE + "Flow26-Windows-x64-v2.2.1.zip." + part
            path = target.with_suffix("." + part)
            print("Downloading", url, flush=True)
            subprocess.run(["curl.exe", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                            "--retry", "4", "--retry-all-errors", "--retry-delay", "3",
                            "--connect-timeout", "30", "--max-time", "900", "-o", path, url], check=True)
            with path.open("rb") as src:
                while block := src.read(8 << 20):
                    sha.update(block)
                    stream.write(block)
            path.unlink()
    if sha.hexdigest() != SOURCE_SHA256:
        raise RuntimeError("The Flow26 2.2.1 archive does not match the tested release.")
    print("Verified base:", sha.hexdigest(), flush=True)


def project_files():
    """Read exact Git blobs, independent of autocrlf and the user's working files."""
    index = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
    entries = []
    for record in index.split(b"\0"):
        if not record:
            continue
        meta, filename = record.split(b"\t", 1)
        if filename.startswith(b"."):
            continue
        mode, oid, stage = meta.split()
        name = "Flow26/" + filename.decode("utf-8")
        if (mode not in (b"100644", b"100755") or stage != b"0" or ".." in Path(name).parts
                or name.casefold().startswith(tuple(n.casefold() for n in RUNTIME))):
            raise ValueError("Unexpected tracked path: " + name)
        entries.append((oid, name))
    objects = subprocess.check_output(["git", "cat-file", "--batch"], cwd=ROOT,
                                      input=b"".join(oid + b"\n" for oid, _ in entries))
    blobs = BytesIO(objects)
    files = {}
    for oid, name in entries:
        actual, kind, size = blobs.readline().split()
        if (actual, kind) != (oid, b"blob"):
            raise ValueError("Unexpected Git object: " + name)
        files[name] = blobs.read(int(size))
        if blobs.read(1) != b"\n":
            raise ValueError("Incomplete Git blob: " + name)
    return files


def manifest(archive):
    result = {}
    seen = set()
    for entry in archive.infolist():
        name = entry.filename
        key = name.rstrip("/").casefold()
        if key in seen or not name.startswith("Flow26/") or ".." in Path(name).parts:
            raise ValueError("Unexpected or duplicate archive entry: " + name)
        seen.add(key)
        if not entry.is_dir():
            result[name] = (entry.file_size, entry.CRC)
    return result


def refresh(work):
    files = project_files()
    zip_path = work / ARCHIVE.name
    download(zip_path)
    with ZipFile(zip_path) as archive:
        original = manifest(archive)
        if "Flow26/models/orientation.onnx" not in original:
            raise ValueError("Missing PP-Human model in the verified runtime")
        for folder in RUNTIME:
            if not any(path.startswith(folder) for path in original):
                raise ValueError("Missing runtime: " + folder)
        # Only the staging copy of our launcher is edited. Every other runtime
        # binary must retain the verified archive's original size and CRC.
        launcher = work / "Flow26.exe"
        launcher.write_bytes(archive.read("Flow26/Flow26.exe"))
        embed_launcher(launcher, files["Flow26/windows/Flow26.ico"])
        files["Flow26/Flow26.exe"] = launcher.read_bytes()
    for name, data in files.items():
        path = work / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    # Force replacement even when two Git versions have equal sizes and timestamps.
    # All archived paths that are absent from this small overlay are copied as-is.
    subprocess.run(["7z.exe", "a", "-tzip", "-mx=3", "-mmt=2", "-bso0", "-up1q1r2x2y2z2w2",
                    zip_path, "Flow26"], cwd=work, check=True)
    with ZipFile(zip_path) as archive:
        after = manifest(archive)
        if set(after) != set(original) | set(files):
            raise ValueError("Unexpected change to archive file list")
        for name, meta in original.items():
            if name not in files and after[name] != meta:
                raise ValueError("An original binary or model changed: " + name)
        for name, data in files.items():
            if archive.read(name) != data:
                raise ValueError("Source verification failed: " + name)
    print("Verified", len(files)-1, "Git files, launcher and", len(after), "total files.", flush=True)
    zip_path.rename(ARCHIVE)


def main():
    if ARCHIVE.exists():
        raise FileExistsError("Use a clean checkout without " + ARCHIVE.name)
    if not shutil.which("7z.exe") or not shutil.which("curl.exe"):
        raise RuntimeError("Windows 7-Zip and curl are required.")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".refresh-") as folder:
        refresh(Path(folder))


if __name__ == "__main__":
    main()
