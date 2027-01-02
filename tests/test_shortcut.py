"""Opt-in Windows runner test. The installer must have run /test <path> /desktop."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SETUP = os.environ.get("FLOW26_SHORTCUT_SETUP")


@unittest.skipUnless(os.name == "nt" and SETUP and os.environ.get("GITHUB_ACTIONS") == "true",
                     "Requires a disposable Windows runner and the built installer")
class DesktopShortcut(unittest.TestCase):
    def powershell(self, script, **env):
        return subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "$ErrorActionPreference = 'Stop'; [Console]::OutputEncoding = [Text.Encoding]::UTF8; "
             "$desk = [Environment]::GetFolderPath('DesktopDirectory'); " + script],
            encoding="utf-8-sig", env={**os.environ, **env}, timeout=30).strip()

    def verify(self, directory, name="Flow26.lnk"):
        # Independent reader. Flow26 itself does not require Windows Script Host.
        self.powershell("""
            $file = Join-Path $desk $env:TEST_LINK
            if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing shortcut" }
            # WScript.Shell may replace non-ANSI characters with '?'.
            # The Windows Explorer reader preserves Unicode and expands 8.3 names.
            $shell = New-Object -ComObject Shell.Application
            $link = $shell.Namespace($desk).ParseName($env:TEST_LINK).GetLink
            $exe = Join-Path $env:TEST_APP 'Flow26.exe'
            $icon = ''
            $index = $link.GetIconLocation([ref]$icon)
            if ($link.Path -ne $exe -or $link.WorkingDirectory -ne $env:TEST_APP -or
                $link.Arguments -or $icon -ne $exe -or $index -ne 0) {
                throw "Invalid link target $($link.Path), directory $($link.WorkingDirectory), icon $icon,$index"
            }
        """, TEST_LINK=name, TEST_APP=str(directory.resolve()))

    def repair(self, directory, ok=True):
        result = subprocess.run([SETUP, "/desktop", str(directory)], timeout=30)
        self.assertEqual(result.returncode, 0 if ok else 1)

    def test_install_upgrade_repair_and_name_collision(self):
        current = Path(__file__).resolve().parents[1]
        self.verify(current)
        desktop = Path(self.powershell("Write-Output $desk"))
        self.assertTrue(desktop.is_absolute())
        first, second = desktop / "Flow26.lnk", desktop / "Flow26 (2).lnk"
        self.assertFalse(second.exists())
        # Use a real installed launcher under a path with spaces and non-ASCII text.
        with tempfile.TemporaryDirectory(prefix="Flow26 中文 ") as tmp:
            folder = Path(tmp)
            self.repair(folder, ok=False)
            self.verify(current)
            for name in ("Flow26.exe", "local_app.py", "windows/Flow26.ico", "python/pythonw.exe"):
                dest = folder / name
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes((current / name).read_bytes())
            self.repair(folder)
            self.verify(folder)
            self.repair(current)
            self.verify(current)
        first.unlink()
        self.repair(current)
        self.verify(current)
        self.assertFalse(second.exists())
        original = first.read_bytes()
        try:
            first.write_bytes(b"unrelated item")
            self.repair(current)
            self.repair(current)
            self.assertEqual(first.read_bytes(), b"unrelated item")
            self.verify(current, second.name)
            self.assertFalse((desktop / "Flow26 (3).lnk").exists())
        finally:
            first.write_bytes(original)
            second.unlink(missing_ok=True)
        self.verify(current)
