"""Split the tested Windows payload and build a SHA-bound .NET installer."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import zipfile


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack():
    archive = Path("Flow26-Windows-x64.zip")
    dest = Path("uploads")
    dest.mkdir()
    with zipfile.ZipFile(archive) as z:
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
    Path("Generated.cs").write_text(source.replace("__ZIP_SHA256__", sha), encoding="utf-8-sig")
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    setup = dest / "Flow26-Setup.exe"
    subprocess.run([compiler, "/target:winexe", "/optimize+", "/reference:System.Windows.Forms.dll",
                    "/reference:System.Drawing.dll", "/reference:System.IO.Compression.dll",
                    "/reference:System.IO.Compression.FileSystem.dll", f"/out:{setup}", "Generated.cs"], check=True)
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
