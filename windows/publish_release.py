"""Publish a fresh, fully verified GitHub Release, keeping prior public releases intact."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

from pack_release import digest

TAG = "flow26-v2.3.1"


def api(route, *args):
    return json.loads(subprocess.check_output(["gh", "api", route, *args], encoding="utf8"))


def main():
    repo, sha = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"]
    if repo != "drownedsnake/yolov11-customer-flow" or os.environ["GITHUB_REF"] != "refs/heads/codex/local-yolo26":
        raise RuntimeError("Wrong release target")
    files = sorted(Path("uploads").iterdir())
    assert {p.name for p in files} == {"Flow26-Setup.exe", "Flow26-Windows-x64-v2.3.1.zip.001",
                                       "Flow26-Windows-x64-v2.3.1.zip.002", "SHA256SUMS.txt"}
    hashes = {p.name: "sha256:" + digest(p) for p in files}
    base = f"repos/{repo}/releases"
    if any(r["tag_name"] == TAG and not r["draft"] for r in api(base)):
        raise RuntimeError("This version is already public")
    ref = ["-f", f"tag_name={TAG}", "-f", f"target_commitish={sha}"]
    release = api(base, "-X", "POST", *ref, "-f", "name=Flow26 2.3.1 · 正反向男女统计、一键增量训练与统一出表",
                  "-F", "body=@windows/RELEASE.md", "-F", "draft=true")
    rid = release["id"]
    assert release["draft"]
    print("Draft", rid, flush=True)

    def upload(p):
        url = f"https://uploads.github.com/{base}/{rid}/assets?name={p.name}"
        print("Uploading", p.name, p.stat().st_size, flush=True)
        for attempt in range(3):
            if attempt:
                assets = api(f"{base}/{rid}/assets")
                existing = next((a for a in assets if a["name"] == p.name), None)
                if existing:
                    if existing.get("digest") == hashes[p.name]:
                        break
                    raise RuntimeError("Incomplete attachment in draft")
            res = subprocess.run(["curl.exe", "-fsS", "--max-time", "900", "-X", "POST", "-T", str(p),
                                  "-H", "Authorization: Bearer " + os.environ["GH_TOKEN"],
                                  "-H", "Content-Type: application/octet-stream", url], stdout=subprocess.PIPE)
            if res.returncode == 0:
                item = json.loads(res.stdout)
                assert item["size"] == p.stat().st_size and item["digest"] == hashes[p.name]
                break
            time.sleep(8)
        else:
            raise RuntimeError(f"Upload failed for {p.name}")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(upload, files))
    uploaded = api(f"{base}/{rid}/assets")
    assert {a["name"]: a["digest"] for a in uploaded if a["state"] == "uploaded"} == hashes
    final = api(f"{base}/{rid}", "-X", "PATCH", *ref, "-F", "draft=false", "-f", "make_latest=true")
    assert not final["draft"] and final["tag_name"] == TAG
    print(final["html_url"])
    for a in final["assets"]:
        print(a["browser_download_url"], a["size"], a["digest"])


if __name__ == "__main__":
    main()
