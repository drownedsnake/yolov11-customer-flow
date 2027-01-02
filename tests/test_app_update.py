"""Release checks never require internet access in CI."""
import hashlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request

import app_update as u
import storage


DATA = b"MZ" + b"sample data"*50
HASH = hashlib.sha256(DATA).hexdigest()


def release(tag="flow26-v2.10.0"):
    asset = dict(browser_download_url=f"{u.RELEASES}/download/{tag}/{u.SETUP}", name=u.SETUP,
                 digest="sha256:" + HASH, state="uploaded", size=len(DATA))
    return dict(tag_name=tag, prerelease=False, draft=False, html_url=f"{u.RELEASES}/tag/{tag}", assets=[asset])


class _Bytes(io.BytesIO):
    status = 200


class UpdateTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(temp).resolve() / "Flow26Data"
        self.enterContext(patch.object(storage, "DATA_ROOT", self.home))
        self.opener = self.enterContext(patch.object(u, "build_opener")).return_value.open

    def mock(self, info, *extras):
        self.opener.side_effect = [_Bytes(json.dumps(info).encode()), *[_Bytes(data) for data in extras]]

    def test_daily_setting_default_disable_and_corrupt(self):
        self.assertTrue(u.auto_enabled())
        self.assertFalse(self.home.exists())
        u._write(attempt=100)
        u.set_auto_enabled(False)
        self.assertFalse(u.auto_enabled())
        self.assertFalse(u._due(u._read(), 100+u.DAY))
        u.set_auto_enabled(True)
        self.assertFalse(u._due(u._read(), 100+u.DAY-1))
        self.assertTrue(u._due(u._read(), 100+u.DAY))
        u._settings().write_text("invalid")
        self.assertFalse(u.auto_enabled())
        self.opener.assert_not_called()

    def test_startup_disabled_for_tests_and_delayed_for_desktop(self):
        root = Mock()
        with patch.object(u.sys, "argv", ["smoke_v2.py"]):
            u.check_on_start(root)
        root.after.assert_not_called()
        with patch.object(u.sys, "argv", ["local_app.py"]), patch.dict("os.environ", clear=True):
            u.check_on_start(root)
        root.after.assert_called_once()
        u.set_auto_enabled(False)
        root._flow_update = u._Update(root)
        root.after.call_args.args[1]()
        self.assertFalse(root._flow_update.busy)
        self.opener.assert_not_called()

    def test_release_selection_numeric_order_and_canonical_url(self):
        for tag in ("flow26-v2.3.3", "flow26-v2.4.0", f"flow26-v{u.CURRENT}"):
            self.mock(release(tag))
            self.assertIsNone(u._latest())
        self.mock(release())
        item = u._latest()
        self.assertEqual(item["sha256"], HASH)
        self.assertEqual(item["tag"], "flow26-v2.10.0")
        req = self.opener.call_args.args[0]
        self.assertEqual(req.full_url, u.API)
        self.assertIsNone(req.data)
        self.assertIsNone(req.get_header("Authorization"))
        self.assertLessEqual(self.opener.call_args.kwargs["timeout"], 15)

    def test_242_can_download_243_and_243_stops_offering_it(self):
        tag = "flow26-v2.4.3"
        candidate = release(tag)
        candidate["assets"][0]["size"] = 410 * 1024**2
        self.mock(candidate)
        with patch.object(u, "CURRENT", "2.4.2"):
            self.assertEqual(u._latest()["size"], 410 * 1024**2)
            self.mock(release(tag), DATA)
            info = u._latest()
            self.assertEqual(info["tag"], tag)
            self.assertEqual(u._download(info, None, threading.Event()).read_bytes(), DATA)
        self.mock(release(tag))
        self.assertIsNone(u._latest())

    def test_241_offers_the_retail_update(self):
        tag = "flow26-v2.4.2"
        self.mock(release(tag), DATA)
        with patch.object(u, "CURRENT", "2.4.1"):
            info = u._latest()
            self.assertEqual(info["tag"], tag)
            self.assertEqual(u._download(info, None, threading.Event()).read_bytes(), DATA)
        self.mock(release(tag))
        self.assertIsNone(u._latest())

    def test_240_finds_and_caches_241_without_launching(self):
        tag = "flow26-v2.4.1"
        self.mock(release(tag), DATA)
        with patch.object(u, "CURRENT", "2.4.0"), patch.object(u.os, "startfile", create=True) as launch:
            info = u._latest()
            self.assertEqual(info["tag"], tag)
            path = u._download(info, None, threading.Event())
            self.assertEqual(path, self.home / "Cache" / "Updates" / tag / "Flow26-Setup.exe")
            self.assertEqual(path.read_bytes(), DATA)
            launch.assert_not_called()

    def test_reject_unstable_foreign_or_malformed_metadata(self):
        for record in (release("v3.0.0"), release("flow26-v3.0.0-beta"), release("flow26-v3.01.0"),
                       {**release(), "draft": True}, {**release(), "prerelease": True},
                       {**release(), "html_url": "https://github.com/other"}, {}, None):
            self.mock(record)
            with self.assertRaises(ValueError):
                u._latest()
        for changes in (dict(state="new"), dict(size=0), dict(size=2**32),
                        dict(browser_download_url="https://github.com.evil.invalid/Flow26-Setup.exe"),
                        dict(digest="sha256:abcd"), dict(digest=None)):
            record = release()
            record["assets"][0].update(changes)
            self.mock(record)
            with self.assertRaises(ValueError):
                u._latest()

    def test_checksum_table_fallback_and_ambiguity(self):
        for count in (0, 1, 2):
            record = release()
            record["assets"][0]["digest"] = None
            table = (f"{HASH}  other.exe\n" + f"{HASH}  {u.SETUP}\r\n"*count).encode()
            record["assets"].append(dict(name=u.CHECKSUMS, size=len(table), state="uploaded",
                browser_download_url=f"{u.RELEASES}/download/{record['tag_name']}/{u.CHECKSUMS}"))
            self.mock(record, table)
            if count == 1:
                self.assertEqual(u._latest()["sha256"], HASH)
            else:
                with self.assertRaises(ValueError):
                    u._latest()

    def test_only_https_pinned_asset_hosts_allowed(self):
        redirect = u._ReleaseRedirect().redirect_request
        req = Request(release()["assets"][0]["browser_download_url"])
        safe = "https://release-assets.githubusercontent.com/project/file?token=abc"
        self.assertEqual(redirect(req, None, 302, "", {}, safe).full_url, safe)
        for bad in (safe.replace("https", "http"), "https://github.com.unsafe.invalid/setup",
                    "https://release-assets.githubusercontent.com@unsafe.invalid/setup",
                    "file:///tmp/setup", "https://other.invalid"):
            with self.assertRaises(ValueError):
                redirect(req, None, 302, "", {}, bad)
        with self.assertRaises(ValueError):
            redirect(Request(u.API), None, 302, "", {}, safe)
        with self.assertRaises(ValueError):
            u._fetch("https://github.com/other/repo", 10)
        self.opener.assert_not_called()

    def test_only_complete_verified_setup_replaces_cache(self):
        self.mock(release(), DATA, DATA+b"x", DATA[:-1], b"x"*len(DATA), DATA)
        info = u._latest()
        stop = threading.Event()
        with patch.object(u.os, "startfile", create=True) as launch:
            path = u._download(info, None, stop)
            self.assertEqual(path, self.home / "Cache/Updates/flow26-v2.10.0" / u.SETUP)
            self.assertEqual(u._download(info, None, stop), path)
            self.assertEqual(self.opener.call_count, 2)
            path.write_bytes(b"z"*len(DATA))
            for reason in ("预期大小", "不完整", "校验失败"):
                with self.assertRaisesRegex(ValueError, reason):
                    u._download(info, None, stop)
                self.assertEqual(path.read_bytes(), b"z"*len(DATA))
            with self.assertRaises(InterruptedError):
                u._download(info, lambda _: stop.set(), stop)
            self.assertEqual(list(path.parent.iterdir()), [path])
            launch.assert_not_called()

    def test_opted_in_daily_download_and_reuse_without_launch(self):
        self.assertFalse(u.auto_download_enabled())
        u.set_auto_download(True)
        self.assertTrue(u.auto_download_enabled())
        self.mock(release(), DATA)
        root = Mock()
        controller = u._Update(root)
        controller.show = Mock()
        with patch.object(u.threading, "Thread") as thread, patch.object(u.os, "startfile", create=True) as launch:
            thread.return_value.start.side_effect = lambda: thread.call_args.kwargs["target"]()
            controller.start(automatic=True)
            for _ in range(2):
                root.after.call_args.args[1]()
            self.assertEqual(self.opener.call_count, 2)
            self.assertIn("校验", controller.show.call_args.args[0])
            self.assertEqual(next(self.home.rglob("*.exe")).read_bytes(), DATA)
            launch.assert_not_called()
        u.set_auto_enabled(False)
        self.assertFalse(u.auto_download_enabled())

    def test_rate_limit_is_persisted_and_never_changes_opt_out(self):
        root = Mock()
        controller = u._Update(root)
        controller.show = Mock()
        u.set_auto_enabled(False)
        self.opener.side_effect = HTTPError(u.API, 429, "", {"Retry-After": "120"}, None)
        with patch.object(u.threading, "Thread") as thread, patch.object(u.time, "time", return_value=300):
            thread.return_value.start.side_effect = lambda: thread.call_args.kwargs["target"]()
            controller.start()
            root.after.call_args.args[1]()
            self.assertFalse(controller.busy)
            self.assertEqual(u._read()["retry"], 420)
            controller.start()
            self.opener.assert_called_once()
        self.assertFalse(u.auto_enabled())

    def test_automatic_failures_are_quiet_and_no_download_without_click(self):
        for error in (True, False):
            u._write(attempt=0)
            root = Mock()
            controller = u._Update(root)
            controller.show = Mock()
            self.opener.side_effect = [TimeoutError()] if error else [_Bytes(json.dumps(release()).encode())]
            with patch.object(u.threading, "Thread") as thread:
                thread.return_value.start.side_effect = lambda: thread.call_args.kwargs["target"]()
                controller.start(automatic=True)
                root.after.call_args.args[1]()
                controller.start(automatic=True)
                self.assertEqual(controller.show.call_count, int(not error))
                self.opener.assert_called_once()
                self.opener.reset_mock()
            self.assertFalse(storage.cache_dir().exists())


if __name__ == "__main__":
    unittest.main()
