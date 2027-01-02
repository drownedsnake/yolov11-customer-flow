"""Opt-out daily release checks. Never execute downloaded code or send project data."""
import hashlib
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import ttk
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import webbrowser

import storage


CURRENT = "2.4.2"
REPO = "drownedsnake/yolov11-customer-flow"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES = f"https://github.com/{REPO}/releases"
SETUP = "Flow26-Setup.exe"
CHECKSUMS = "SHA256SUMS.txt"
DAY = 86400
TAG = re.compile(r"flow26-v(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})")
CDN = {"release-assets.githubusercontent.com", "objects.githubusercontent.com",
       "github-releases.githubusercontent.com"}


def _settings():
    return storage._validate(storage.settings_dir() / "updates.json", storage.settings_dir())


def _read():
    try:
        settings = json.loads(_settings().read_text(encoding="utf-8"))
        if isinstance(settings, dict):
            return settings
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RuntimeError):
        pass
    # Don't silently re-enable network access after a corrupt preference.
    return {"auto": False}


def _write(**changes):
    settings = {**_read(), **changes}
    folder = storage.ensure_settings()
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        target = Path(tmp.name)
    try:
        target.write_text(json.dumps(settings), encoding="utf-8")
        os.replace(target, _settings())
    finally:
        target.unlink(missing_ok=True)


def auto_enabled():
    return _read().get("auto", True) is True


def set_auto_enabled(enabled):
    if type(enabled) is not bool:
        raise ValueError("自动检查更新设置无效。")
    _write(auto=enabled)


def auto_download_enabled():
    prefs = _read()
    return prefs.get("auto", True) is True and prefs.get("download") is True


def set_auto_download(enabled):
    if type(enabled) is not bool:
        raise ValueError("自动下载设置无效。")
    _write(download=enabled)


def _due(settings, now):
    stamp = settings.get("attempt")
    return settings.get("auto", True) is True and (type(stamp) is not int or not 0 <= now-stamp < DAY)


class _ReleaseRedirect(HTTPRedirectHandler):
    """GitHub's asset endpoints use short-lived CDN links. No API redirects."""
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        address = urlsplit(newurl)
        if req.full_url == API or address.scheme != "https" or address.netloc not in CDN:
            raise ValueError("更新地址发生异常跳转，已停止。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url, limit, *, stream=None, expected=None, progress=None, cancel=None):
    if url != API:
        prefix, _, name = url.rpartition("/")
        path, _, tag = prefix.rpartition("/")
        if path != RELEASES + "/download" or not TAG.fullmatch(tag) or name not in (SETUP, CHECKSUMS):
            raise ValueError("更新文件来源不正确。")
    request = Request(url, headers={"User-Agent": "Flow26-Updater", "Accept-Encoding": "identity"})
    deadline = time.monotonic() + (240 if stream else 25)
    body, count, sha = bytearray(), 0, hashlib.sha256()
    with build_opener(_ReleaseRedirect()).open(request, timeout=12) as response:
        if response.status != 200:
            raise ValueError("更新服务器未返回完整内容。")
        while True:
            if cancel and cancel.is_set():
                raise InterruptedError
            if time.monotonic() > deadline:
                raise TimeoutError
            block = response.read(min(256 * 1024, limit-count+1))
            if not block:
                break
            count += len(block)
            if count > limit:
                raise ValueError("更新文件超出预期大小。")
            if stream is None:
                body.extend(block)
            else:
                stream.write(block)
                sha.update(block)
                if progress:
                    progress(count)
    if expected is not None and count != expected:
        raise ValueError("下载不完整，请重新下载。")
    return sha.hexdigest() if stream is not None else bytes(body)


def _asset(release, name, maximum):
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise ValueError("版本信息缺少附件列表。")
    matches = [a for a in assets if isinstance(a, dict) and a.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"发布页缺少唯一的 {name}。")
    asset, url = matches[0], f"{RELEASES}/download/{release['tag_name']}/{name}"
    size = asset.get("size")
    if (asset.get("browser_download_url") != url or asset.get("state") != "uploaded"
            or type(size) is not int or not 0 < size <= maximum):
        raise ValueError(f"{name} 来源或大小异常。")
    return url, size, asset.get("digest")


def _latest():
    release = json.loads(_fetch(API, 2 << 20))
    if not isinstance(release, dict):
        raise ValueError("更新服务器返回的版本信息无效。")
    tag = release.get("tag_name")
    match = TAG.fullmatch(tag) if isinstance(tag, str) else None
    if (not match or release.get("draft") is not False or release.get("prerelease") is not False
            or release.get("html_url") != f"{RELEASES}/tag/{tag}"):
        raise ValueError("未找到符合要求的 Flow26 正式版本。")
    if tuple(map(int, match.groups())) <= tuple(map(int, CURRENT.split("."))):
        return None
    url, size, digest = _asset(release, SETUP, 512 << 20)
    if digest is None:
        source, length, _ = _asset(release, CHECKSUMS, 64 << 10)
        text = _fetch(source, length, expected=length).decode("ascii")
        hashes = [line.split()[0] for line in text.splitlines()
                  if len(line.split()) == 2 and line.split()[1] in (SETUP, "*" + SETUP)]
        if len(hashes) != 1:
            raise ValueError("校验表没有唯一的安装包 SHA-256。")
        digest = "sha256:" + hashes[0]
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-fA-F]{64}", digest):
        raise ValueError("安装包校验信息不完整。")
    return dict(tag=tag, url=url, size=size, sha256=digest[7:].lower())


def _download(info, progress, cancel):
    tag, size = info["tag"], info["size"]
    if (not TAG.fullmatch(tag) or info["url"] != f"{RELEASES}/download/{tag}/{SETUP}"
            or type(size) is not int or not 0 < size <= 512 << 20):
        raise ValueError("安装包信息无效。")
    folder = storage._ensure(storage.ensure_cache() / "Updates" / tag)
    target = storage._validate(folder / SETUP, folder)
    if cancel.is_set():
        raise InterruptedError
    if target.is_file() and target.stat().st_size == size:
        with target.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() == info["sha256"]:
                return target
    tmp = tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False)
    partial = Path(tmp.name)
    try:
        with tmp:
            sha = _fetch(info["url"], size, stream=tmp, expected=size, progress=progress, cancel=cancel)
        if cancel.is_set():
            raise InterruptedError
        if sha != info["sha256"]:
            raise ValueError("安装包 SHA-256 校验失败，已丢弃本次下载。")
        os.replace(partial, storage._validate(target, folder))
        return target
    finally:
        partial.unlink(missing_ok=True)


def _error(exc):
    if isinstance(exc, HTTPError):
        if exc.code in (403, 429):
            return "GitHub 暂时限制访问，请稍后重试。"
        return f"GitHub 返回 HTTP {exc.code}，请稍后重试。"
    if isinstance(exc, (TimeoutError, URLError, ConnectionError)):
        return "无法连接 GitHub。请检查网络、系统时间和证书后重试。"
    if isinstance(exc, (json.JSONDecodeError, UnicodeError)):
        return "无法解析 GitHub 返回的更新信息。"
    if isinstance(exc, (OSError, ValueError)):
        return str(exc)[:320]
    return "无法完成更新，请稍后重试。"


class _Update:
    def __init__(self, root):
        self.root = root
        self.window = None
        self.busy = False
        self.cancel = threading.Event()

    def show(self, title, details, action=None):
        from local_app import FONT, MUTED
        if self.window is None:
            win = self.window = tk.Toplevel(self.root)
            win.transient(self.root)
            win.title("Flow26    |    软件更新")
            win.protocol("WM_DELETE_WINDOW", self.close)
            win.bind("<Escape>", self.close)
        win = self.window
        for child in win.winfo_children():
            child.destroy()
        panel = ttk.Frame(win, padding=20)
        panel.pack(fill="both", expand=True)
        self.headline = ttk.Label(panel, text=title, font=(FONT, -18, "bold"))
        self.headline.pack(anchor="w")
        box = tk.Text(panel, width=70, height=6, wrap="char", borderwidth=0, highlightthickness=0,
                      font=(FONT, -13), foreground=MUTED, background="white")
        box.insert("1.0", details)
        box.configure(state="disabled")
        box.pack(fill="both", expand=True, pady=12)
        buttons = ttk.Frame(panel)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="GitHub 发布页", width=0,
                   command=lambda: webbrowser.open(RELEASES)).pack(side="left")
        ttk.Button(buttons, text="取消" if self.busy else "关闭", width=0,
                   command=self.close).pack(side="right")
        if action:
            ttk.Button(buttons, text=action[0], command=action[1], style="Go.TButton",
                       width=0).pack(side="right", padx=8)
        win.lift()

    def close(self, event=None):
        self.cancel.set()
        if self.window is not None:
            self.window.destroy()
            self.window = None

    def start(self, automatic=False, info=None):
        if self.busy:
            if self.window is None and not self.cancel.is_set():
                self.show("正在检查更新…", "正在读取 GitHub 最新正式版本。")
            elif self.window:
                self.window.lift()
            return
        if info is None:
            now = int(time.time())
            prefs = _read()
            if automatic and not _due(prefs, now):
                return
            retry = prefs.get("retry")
            if type(retry) is int and now < retry <= now + DAY:
                if not automatic:
                    self.show("请稍后重试", "GitHub 暂时限制访问，可直接打开发布页查看。")
                return
            try:
                _write(attempt=now)
            except (ValueError, RuntimeError, OSError):
                if automatic:
                    return
        self.busy = True
        self.cancel.clear()
        if info:
            self.show("正在下载安装包…", "下载完成后会校验 SHA-256。你可以取消本次下载。")
        elif not automatic:
            self.show("正在检查更新…", "正在读取 GitHub 最新正式版本。")
        events = Queue()

        def worker():
            try:
                progress = lambda n: events.put(("progress", n))
                result = _download(info, progress, self.cancel) if info else _latest()
                events.put(("done", result))
            except Exception as exc:
                events.put(("error", exc))

        def poll():
            while True:
                try:
                    kind, value = events.get_nowait()
                except Empty:
                    self.root.after(100, poll)
                    return
                if kind != "progress":
                    break
                if self.window:
                    self.headline.configure(text=f"正在下载安装包   {value / info['size']:.0%}")
            self.busy = False
            if self.cancel.is_set():
                return
            silent = automatic and self.window is None
            if kind == "error":
                if isinstance(value, HTTPError) and value.code in (403, 429):
                    delay = str((value.headers or {}).get("Retry-After", ""))
                    delay = int(delay) if re.fullmatch(r"[0-9]{1,6}", delay) else 900
                    try:
                        _write(retry=int(time.time()) + min(DAY, max(60, delay)))
                    except (OSError, ValueError, RuntimeError):
                        pass
                if not silent:
                    self.show("未能完成更新", _error(value) + "\n\n可在发布页手动下载安装包。\n" + RELEASES)
            elif info:
                def open_folder():
                    try:
                        os.startfile(str(value.parent))
                    except (AttributeError, OSError):
                        self.show("请手动打开安装包目录", str(value.parent))
                self.show("安装包已通过 SHA-256 校验", f"保存报表后退出 Flow26，打开文件夹并双击 {SETUP}。"
                          f"安装到新目录，保留原目录和 Flow26Data。\n\n{value}", ("打开文件夹", open_folder))
            elif value and silent and auto_download_enabled():
                self.start(info=value)
            elif value and (not silent or auto_enabled()):
                self.show(f"发现新版本  {value['tag'].removeprefix('flow26-v')}",
                          f"当前版本 {CURRENT}，安装包 {value['size'] / 2**20:.1f} MB。\n"
                          "从 GitHub 下载并校验安装包。安装需手动启动，完整运行库可能需要额外下载。"
                          "\n本次检查不上传录像、标注或模型。", ("下载并校验", lambda: self.start(info=value)))
            elif not silent:
                self.show("已是最新版本", f"当前版本 {CURRENT}。暂未发布更新的正式版。")

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(100, poll)


def _controller(root):
    if not hasattr(root, "_flow_update"):
        root._flow_update = _Update(root)
    return root._flow_update


def check_now(root):
    _controller(root).start()


def check_on_start(root):
    if (Path(sys.argv[0]).name.lower() not in {"local_app.py", "flow26.exe"}
            or any(os.getenv(flag) for flag in ("FLOW26_DISABLE_UPDATES", "FLOW26_TEST", "CI", "PYTEST_CURRENT_TEST"))):
        return
    root.after(1800, lambda: _controller(root).start(automatic=True))
