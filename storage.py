"""Writable desktop data is portable with the installed application.

Only the explicit 'import history' picker knows the old per-user location.
Neither the process working directory nor selected media define an output root.
"""
from datetime import datetime
import os
from pathlib import Path, PureWindowsPath
import tempfile


DATA_ROOT = Path(__file__).resolve().parent / "Flow26Data"


def projects_dir():
    return DATA_ROOT / "Training"


def training_project():
    return projects_dir() / "Default"


def legacy_project():
    base = os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share"
    return Path(base) / "Flow26" / "Training"


def reports_dir():
    return DATA_ROOT / "Reports"


def settings_dir():
    return DATA_ROOT / "Settings"


def cache_dir():
    return DATA_ROOT / "Cache"


def _validate(path, folder):
    """Check the spelling *and* the actual destination, even before mkdir."""
    path = Path(path)
    if not path.is_absolute() or not path.is_relative_to(folder) or not path.is_relative_to(DATA_ROOT):
        raise ValueError(f"请将文件保存在安装目录下的 {folder} 中。")
    parts = path.relative_to(DATA_ROOT).parts
    for name in parts:
        if (name in (".", "..") or name[-1] in " ." or PureWindowsPath(name).is_reserved()
                or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)):
            raise ValueError(f"名称无效，请在 {folder} 内使用普通文件或文件夹名。")
    current = DATA_ROOT
    for name in ("", *parts):
        if name:
            current /= name
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError(f"数据目录不支持链接或目录联接，请检查 {current}。")
    try:
        if path.resolve() != path:
            raise ValueError(f"数据目录不能重定向，请检查 {path}。")
    except RuntimeError as exc:
        raise ValueError(f"数据目录存在循环链接，请检查 {path}。") from exc
    return path


def _ensure(folder):
    folder = _validate(folder, DATA_ROOT)
    folder.mkdir(parents=True, exist_ok=True)
    return _validate(folder, DATA_ROOT)


def ensure_project(path):
    path = Path(path)
    if path.parent != projects_dir():
        raise ValueError(f"请选择 {projects_dir()} 下的项目。")
    _validate(path, projects_dir())
    for name in ("samples", "training", "attribute_runs", "attribute_photos/male",
                 "attribute_photos/female", ".quick_training.json"):
        _validate(path / name, path)
    return _ensure(path)


def ensure_reports():
    return _ensure(reports_dir())


def monthly_reports():
    return _ensure(ensure_reports() / datetime.now().strftime("%Y-%m"))


def check_report(path):
    path = _validate(path, reports_dir())
    if path == reports_dir() or path.is_dir():
        raise ValueError("请选择报表文件名。")
    return path


def ensure_settings():
    return _ensure(settings_dir())


def ensure_presets():
    return _ensure(settings_dir() / "Presets")


def check_preset(path):
    path = _validate(path, settings_dir() / "Presets")
    if path.suffix.lower() != ".json" or path.is_dir():
        raise ValueError("机位文件请使用 .json 扩展名。")
    return path


def ensure_cache():
    return _ensure(cache_dir())


def prepare_desktop():
    """Fail clearly on read-only installations. Never fall back to a video folder."""
    for folder in (ensure_cache(), ensure_settings(), ensure_presets(),
                   _ensure(projects_dir()), ensure_reports()):
        with tempfile.NamedTemporaryFile(dir=folder):
            pass
    # openpyxl uses the process temporary folder for streaming worksheet XML.
    tempfile.tempdir = str(cache_dir())
