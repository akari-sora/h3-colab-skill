# -*- coding: utf-8 -*-
"""The model licence step (scripts/h3license.py): no download before the MiniMax H3 licence is accepted, except
that an existing install is never stopped.

The three paths: a fresh install with no terminal and no switch stops (exit 65); --accept-license,
H3MAC_ACCEPT_LICENSE=1 or "accept" at a terminal accept and record how; an install that already has weights or
stores prints the terms once and records "existing-install".

  python3 -m unittest discover -s tests
"""
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("H3MAC_HOME", tempfile.mkdtemp(prefix="h3mac-home-"))  # never the real ~/h3
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import h3license  # noqa: E402

TEXT = "替身授權文字 stand-in licence text\n".encode("utf-8") * 20
TERMS = ("歐盟、英國、南韓、美國", "第 V.4 條", "機器生成", "第 13 條", "第 IV.2 條", "第 IV.1 條", "含衍生模型", "第 III.1、V.2 條",
         "第 V.5 條", "第 III.2、III.4 條", "第 V.3 條", "the EU, the UK, the Republic of Korea and the USA", "section V.4",
         "machine-generated", "Model Derivatives included", "section IV.1", "sections III.1, V.2",
         "at least as protective as section V and Exhibit A", "section V.5", "sections III.2, III.4", "section V.3", "sha256")


class Tty(io.StringIO):
    def isatty(self):
        return True


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Gate(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.record = self.dir / "cfg" / "license-accepted.json"
        self.text = self.dir / "models" / "MiniMax-H3" / "LICENSE"
        self.fetched = []
        self.lines = []
        for name, value in (("SHA256", hashlib.sha256(TEXT).hexdigest()), ("SIZE", len(TEXT))):
            patcher = mock.patch.object(h3license, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for var in (h3license.RECORD_ENV,) + h3license.ACCEPT_ENVS:
            os.environ.pop(var, None)

    def opener(self, url, timeout):
        self.fetched.append(url)
        return Response(TEXT)

    def ensure(self, stdin=None, accept=False, existing=False, opener=None, ask=False):
        return h3license.ensure(self.record, self.text, accept=accept, existing=existing, ask=ask,
                                stdin=stdin or io.StringIO(""), say=self.lines.append, opener=opener or self.opener)

    def offline(self, url, timeout):
        raise OSError("offline")

    def assert_terms_shown(self):
        shown = "\n".join(self.lines)
        for needle in TERMS:
            self.assertIn(needle, shown)

    def saved(self):
        return json.loads(self.record.read_text(encoding="utf-8"))

    # path 1: a fresh install nobody accepted for stops
    def test_fresh_install_without_terminal_or_switch_stops_before_anything(self):
        with mock.patch("builtins.print") as said, self.assertRaises(SystemExit) as stop:
            self.ensure()
        self.assertEqual(stop.exception.code, 65)
        self.assertIn("H3MAC_ACCEPT_LICENSE=1", str(said.call_args))  # the message names every way forward
        self.assertIn("--accept-license", str(said.call_args))
        self.assertNotIn("setup", str(said.call_args))  # h3run.py (Colab) prints it too and has no setup command
        self.assertFalse(self.record.exists())
        self.assert_terms_shown()  # shown even when it stops
        self.assertNotIn(h3license.RECORD_ENV, os.environ)

    def test_fresh_install_offline_stops(self):
        with mock.patch("builtins.print"), self.assertRaises(SystemExit) as stop:
            self.ensure(opener=self.offline)
        self.assertEqual(stop.exception.code, 65)
        self.assertFalse(self.record.exists())

    def test_offline_the_flag_or_the_switch_go_on_with_the_built_in_terms(self):
        for kw, env, via in ((dict(accept=True), {}, "flag"), ({}, {"H3MAC_ACCEPT_LICENSE": "1"}, "env")):
            self.record.unlink(missing_ok=True)
            self.lines.clear()
            with mock.patch.dict(os.environ, env):
                record = self.ensure(opener=self.offline, **kw)
            self.assertEqual((record["via"], record["file"]), (via, None))
            self.assert_terms_shown()
            self.assertIn(h3license.PAGE, "\n".join(self.lines))

    def test_anything_else_at_a_terminal_stops(self):
        for answer in ("later", "y", "yes", "同意"):  # only what the prompt asks for
            with mock.patch("builtins.print"), self.assertRaises(SystemExit):
                self.ensure(stdin=Tty(answer + "\n"))
            self.assertFalse(self.record.exists(), answer)

    def test_a_different_download_stops(self):
        with mock.patch("builtins.print") as said, self.assertRaises(SystemExit):
            self.ensure(accept=True, opener=lambda url, timeout: Response(TEXT + b"!"))
        self.assertIn("sha256", str(said.call_args))
        self.assertFalse(self.record.exists() or self.text.exists())

    def test_a_record_for_other_text_or_without_how_and_when_asks_again(self):
        self.record.parent.mkdir(parents=True)
        full = {"sha256": h3license.SHA256, "via": "tty", "accepted_at": "then"}
        for rec in ({**full, "sha256": "0" * 64}, {**full, "via": ""}, {**full, "accepted_at": None},
                    {"sha256": h3license.SHA256}):  # the sha256 is public
            self.record.write_text(json.dumps(rec), encoding="utf-8")
            with mock.patch("builtins.print"), self.assertRaises(SystemExit):
                self.ensure()
        self.record.write_text(json.dumps(full), encoding="utf-8")
        self.assertEqual(self.ensure(), full)

    # a folder that cannot be written (a read-only ~/.config): a file stands where the folder should be
    def block(self):
        (self.dir / "cfg").write_text("in the way", encoding="utf-8")

    def test_unwritable_record_the_flag_the_switch_or_an_existing_install_warn_and_go_on(self):
        self.block()
        for kw, env, via in ((dict(accept=True), {}, "flag"), ({}, {"H3MAC_ACCEPT_LICENSE": "1"}, "env"),
                             (dict(existing=True), {}, "existing-install")):
            self.lines.clear()
            with mock.patch.dict(os.environ, env):
                rec = self.ensure(**kw)
                self.assertEqual(rec["via"], via)
                self.assert_terms_shown()
                warned = [line for line in self.lines if "寫不進" in line]
                self.assertEqual(len(warned), 1)
                self.assertIn(h3license.RECORD_ENV, warned[0])
                here = Path(os.environ[h3license.RECORD_ENV])  # this run's record, for the engine's own check
                self.assertEqual(h3license.record(here), rec)
                self.assertNotEqual(here, self.record)
                self.assertNotIn("記在", self.lines[-1])

    def test_unwritable_record_a_typed_accept_stops_and_names_the_variable(self):
        self.block()
        with mock.patch("builtins.print") as said, self.assertRaises(SystemExit) as stop:
            self.ensure(stdin=Tty("accept\n"))
        self.assertEqual(stop.exception.code, 65)
        self.assertIn(h3license.RECORD_ENV, str(said.call_args))
        self.assertFalse(any("輸入 accept" in line for line in self.lines))  # said before they read and type

    def test_a_yes_replaces_an_existing_install_record(self):
        for kw, env, via in ((dict(accept=True), {}, "flag"), ({}, {"H3MAC_ACCEPT_LICENSE": "1"}, "env")):
            self.record.unlink(missing_ok=True)
            self.ensure(existing=True)
            with mock.patch.dict(os.environ, env):
                self.assertEqual(self.ensure(existing=True, **kw)["via"], via)
            self.assertEqual(self.saved()["via"], via)
            self.assertEqual(self.ensure(accept=True)["via"], via)  # and stays: somebody agreed

    def test_only_setup_asks_a_person_with_such_a_record_and_only_without_an_install(self):
        self.ensure(existing=True)
        for kw in (dict(), dict(existing=True), dict(existing=True, ask=True)):  # a run; an install, in setup too
            stdin = Tty("no\n")
            self.assertEqual(self.ensure(stdin=stdin, **kw)["via"], "existing-install")
            self.assertEqual(stdin.tell(), 0)  # nothing was asked
        self.assertEqual(self.ensure(ask=True)["via"], "existing-install")  # no terminal
        with self.assertRaises(SystemExit) as stop:
            self.ensure(stdin=Tty("no\n"), ask=True)
        self.assertEqual((stop.exception.code, self.saved()["via"]), (65, "existing-install"))
        self.assertEqual(self.ensure(stdin=Tty("accept\n"), ask=True)["via"], "tty")
        self.assertEqual(self.saved()["via"], "tty")

    def test_a_yes_that_cannot_replace_such_a_record_does_not_stop_a_run(self):
        def wrong(url, timeout):
            self.fetched.append(url)
            return Response(TEXT + b"x")

        self.addCleanup(lambda: self.record.parent.chmod(0o700))
        for kw, env in ((dict(accept=True), {}), ({}, {"H3MAC_ACCEPT_LICENSE": "1"})):
            for opener, mode, downloads in ((wrong, 0o700, 1), (wrong, 0o500, 0)):
                self.record.parent.mkdir(exist_ok=True)
                self.record.parent.chmod(0o700)
                self.record.unlink(missing_ok=True)
                self.ensure(existing=True)
                self.text.unlink(missing_ok=True)
                h3license._not_replaced.clear()
                self.record.parent.chmod(mode)
                self.fetched.clear()
                with mock.patch.dict(os.environ, env):
                    for _ in range(2):
                        self.lines.clear()
                        self.assertEqual(self.ensure(opener=opener, **kw)["via"], "existing-install")
                        said = [line for line in self.lines if "下載授權全文" not in line]
                        self.assertEqual(len(said), 1, said)
                        self.assertIn("沒有記下來", said[0])
                self.assertEqual(len(self.fetched), downloads)  # not once more in the same process
                self.assertEqual(self.saved()["via"], "existing-install")

    def test_offline_a_yes_replaces_such_a_record_with_the_built_in_terms(self):
        for kw, env, via in ((dict(accept=True), {}, "flag"), ({}, {"H3MAC_ACCEPT_LICENSE": "1"}, "env")):
            self.record.unlink(missing_ok=True)
            self.ensure(existing=True)
            self.text.unlink(missing_ok=True)
            self.lines.clear()
            with mock.patch.dict(os.environ, env):
                self.assertEqual(self.ensure(opener=self.offline, **kw)["via"], via)
            self.assert_terms_shown()
            self.assertEqual((self.saved()["via"], self.saved()["file"]), (via, None))

    def test_a_run_nobody_was_asked_in_keeps_a_yes_saved_meanwhile(self):
        def slow(url, timeout):  # while the text is on its way, somebody accepts in the web UI
            h3license.accept("ui", self.record)
            return Response(TEXT)

        self.assertEqual(self.ensure(existing=True, opener=slow)["via"], "ui")
        self.assertEqual(self.saved()["via"], "ui")

    def test_a_yes_between_the_last_look_and_the_rename_is_kept(self):
        rename, others = os.replace, []

        def late(src, dst):
            if Path(dst) == self.record and not others:
                others.append(threading.Thread(target=h3license.accept, args=("ui", self.record)))
                others[0].start()
                others[0].join(0.5)  # it waits for the lock; without one it would be done now
            rename(src, dst)

        with mock.patch.object(h3license.os, "replace", late):
            self.ensure(existing=True)
            others[0].join(10)
        self.assertEqual(self.saved()["via"], "ui")
        self.assertEqual([p.name for p in self.record.parent.iterdir()], [self.record.name])

    def test_windows_has_no_fcntl_and_cannot_open_a_folder(self):
        code = "import sys; sys.modules['fcntl'] = None; import h3license, h3run, h3local; print(h3license.fcntl)"
        ran = subprocess.run([sys.executable, "-c", code], cwd=Path(h3license.__file__).parent, capture_output=True, text=True,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual((ran.returncode, ran.stdout.strip()), (0, "None"), ran.stderr)
        real = os.open

        def no_folders(path, *args, **kwargs):
            if os.path.isdir(path):
                raise PermissionError(13, "Permission denied", str(path))
            return real(path, *args, **kwargs)

        with mock.patch.object(h3license, "fcntl", None), mock.patch.object(os, "open", no_folders):
            self.assertEqual(self.ensure(existing=True)["via"], "existing-install")
            self.assertEqual(self.ensure(accept=True)["via"], "flag")
            self.assertEqual(self.saved()["via"], "flag")
        self.assertEqual([p.name for p in self.record.parent.iterdir()], [self.record.name])

    def test_a_record_folder_nobody_can_enter_stops_before_the_terms(self):
        self.record.parent.mkdir()
        self.record.parent.chmod(0)
        self.addCleanup(lambda: self.record.parent.chmod(0o700))
        with mock.patch("builtins.print") as said, self.assertRaises(SystemExit) as stop:
            self.ensure(stdin=Tty("accept\n"))
        self.assertEqual(stop.exception.code, 65)
        self.assertIn(h3license.RECORD_ENV, str(said.call_args))
        self.assertEqual((self.lines, self.fetched), ([], []))

    def test_a_folder_at_the_record_path_stops_before_the_terms(self):
        self.record.mkdir(parents=True)
        with mock.patch("builtins.print") as said, self.assertRaises(SystemExit) as stop:
            self.ensure(stdin=Tty("accept\n"))
        self.assertEqual(stop.exception.code, 65)
        self.assertIn(h3license.RECORD_ENV, str(said.call_args))
        self.assertEqual((self.lines, self.fetched), ([], []))

    def test_a_write_that_fails_leaves_no_temporary_file(self):
        self.record.mkdir(parents=True)  # a folder where the record should be
        with self.assertRaises(OSError):
            h3license.accept("ui", self.record)
        self.assertEqual([p.name for p in self.record.parent.iterdir()], [self.record.name])

    def test_every_point_starts_with_a_short_label(self):
        for lang in h3license.POINTS:
            for point in h3license.points(lang):
                label = re.match(r"(.+?)(?:：|: )", point)
                self.assertTrue(label and len(label[1]) < 100, (lang, point[:60]))

    def test_acceptances_at_the_same_time_all_succeed(self):
        with ThreadPoolExecutor(8) as pool:
            for f in [pool.submit(h3license.accept, "ui", self.record) for _ in range(200)]:
                f.result()
        self.assertEqual(self.saved()["via"], "ui")
        self.assertEqual([p.name for p in self.record.parent.iterdir()], [self.record.name])  # no leftovers
        self.assertEqual(stat.S_IMODE(self.record.stat().st_mode), 0o600)

    def test_unwritable_record_nobody_accepted_stops_and_names_the_variable(self):
        self.block()
        self.text = self.record.parent / "text.txt"  # beside the record, as on Colab and with h3local.py
        with mock.patch("builtins.print"), self.assertRaises(SystemExit) as stop:
            self.ensure()
        self.assertEqual(stop.exception.code, 65)
        self.assertTrue(any(h3license.RECORD_ENV in line for line in self.lines))

    def test_unwritable_text_folder_shows_the_built_in_terms(self):
        self.text.parent.parent.mkdir(parents=True)
        self.text.parent.write_text("in the way", encoding="utf-8")
        rec = self.ensure(accept=True)
        self.assertEqual((rec["via"], rec["file"]), ("flag", None))
        self.assertTrue(any("存不進" in line for line in self.lines))

    # what the web UI and the MCP server ask before a job
    def standing(self, **env):
        with mock.patch.dict(os.environ, {h3license.RECORD_ENV: str(self.record), **env}):
            return h3license.standing(by="ui", say=self.lines.append)

    def test_standing_is_the_record_the_older_record_or_the_switch(self):
        self.assertIsNone(self.standing())
        self.assertEqual(self.lines, [])
        rec = self.standing(H3MAC_ACCEPT_LICENSE="1")
        self.assertEqual((rec["via"], rec["env_var"], rec["by"]), ("env", "H3MAC_ACCEPT_LICENSE", "ui"))
        self.assertEqual(self.saved(), rec)
        self.assert_terms_shown()
        self.lines.clear()
        self.assertEqual(self.standing(), rec)  # the record counts from now on, silently
        self.assertEqual(self.lines, [])
        self.record.unlink()
        home = self.dir / "h3"
        home.mkdir()
        (home / "license-accepted.json").write_text(
            json.dumps({"sha256": h3license.SHA256, "method": "tty", "accepted_at": "then"}), encoding="utf-8")
        self.assertEqual(self.standing(H3MAC_HOME=str(home))["via"], "tty")
        self.assertEqual(self.saved()["accepted_at"], "then")

    def test_standing_the_switch_replaces_an_existing_install_record(self):
        self.ensure(existing=True)
        self.assertEqual(self.standing()["via"], "existing-install")
        self.assertEqual(self.standing(MINIMAX_H3_ACCEPT_LICENSE="accepted")["via"], "env")
        self.assertEqual(self.saved()["via"], "env")

    def test_standing_goes_on_when_the_record_cannot_be_written(self):
        self.block()
        self.assertEqual(self.standing(H3MAC_ACCEPT_LICENSE="1")["via"], "env")
        self.assertTrue(any(h3license.RECORD_ENV in line for line in self.lines))
        with self.assertRaises(OSError):  # a person agreed on screen: the interface has to say it was not saved
            h3license.accept("ui", self.record)

    def test_the_switch_takes_the_same_values_as_the_engine(self):
        for value, on in (("1", True), ("true", True), ("Yes", True), ("y", True), ("on", True), ("accepted", True),
                          ("0", False), ("no", False), ("", False)):
            self.assertEqual(h3license.env_accepts({"H3MAC_ACCEPT_LICENSE": value}) is not None, on, value)

    # path 2: accepted by the flag, the switch or a terminal
    def test_flag_records_the_sha256_of_the_text_shown(self):
        record = self.ensure(accept=True)
        self.assert_terms_shown()
        self.assertEqual(self.fetched, [h3license.URL])
        self.assertEqual(self.text.read_bytes(), TEXT)
        self.assertEqual(self.saved(), record)
        self.assertEqual((record["sha256"], record["via"]), (hashlib.sha256(TEXT).hexdigest(), "flag"))
        self.assertTrue(record["accepted_at"].endswith("+00:00"))
        self.assertEqual(stat.S_IMODE(self.record.stat().st_mode), 0o600)
        self.assertEqual(os.environ[h3license.RECORD_ENV], str(self.record))  # handed to the engine's own gate

    def test_the_switch_for_services_accepts_and_says_so(self):
        for var in h3license.ACCEPT_ENVS:
            self.record.unlink(missing_ok=True)
            self.lines.clear()
            with mock.patch.dict(os.environ, {var: "1"}):
                record = self.ensure()
            self.assertEqual((record["via"], record["env_var"]), ("env", var))
            self.assertTrue(any(f"{var}=1" in line for line in self.lines), var)
            self.assert_terms_shown()

    def test_typed_accept_at_a_terminal(self):
        self.assertEqual(self.ensure(stdin=Tty("Accept\n"))["via"], "tty")
        self.assertTrue(any("輸入 accept" in line for line in self.lines))

    # path 3: an existing install is never stopped
    def test_existing_install_prints_the_terms_once_and_goes_on(self):
        record = self.ensure(existing=True)
        self.assertEqual(record["via"], "existing-install")
        self.assert_terms_shown()
        self.lines.clear()
        self.ensure(existing=True)
        self.assertEqual(len(self.lines), 1)  # once: the record counts from now on

    def test_existing_install_offline_still_goes_on(self):
        record = self.ensure(existing=True, opener=self.offline)
        self.assertEqual((record["via"], record["file"]), ("existing-install", None))
        self.assertIn(h3license.PAGE, "\n".join(self.lines))

    def test_a_flag_on_an_existing_install_records_the_flag(self):
        self.assertEqual(self.ensure(accept=True, existing=True)["via"], "flag")

    # the rest
    def test_a_matching_record_is_one_line_and_no_download(self):
        self.ensure(accept=True)
        self.lines.clear()
        self.ensure()
        self.assertEqual(len(self.lines), 1)
        self.assertIn("有紀錄（flag）", self.lines[0])
        self.assertEqual(len(self.fetched), 1)

    def test_the_text_already_beside_the_weights_is_not_downloaded_again(self):
        self.text.parent.mkdir(parents=True)
        self.text.write_bytes(TEXT)
        self.ensure(accept=True)
        self.assertEqual(self.fetched, [])

    def test_interface_for_a_user_interface(self):
        self.assertFalse(h3license.accepted(self.record))
        self.assertIsNone(h3license.record(self.record))
        rec = h3license.accept("ui", self.record, by="web ui")
        self.assertTrue(h3license.accepted(self.record))
        self.assertEqual(h3license.record(self.record), rec)
        self.assertEqual(set(rec), {"license", "url", "sha256", "file", "accepted_at", "via", "by", "key_terms"})
        self.assertEqual(rec["url"], h3license.PAGE)
        for lang, marks in (("zh-TW", ("第 12 條", "第 13 條", "III.1、V.2", "接收者或使用者", "III.2、III.4")),
                            ("zh-CN", ("第 12 条", "第 13 条", "III.1、V.2", "接收者或用户", "III.2、III.4")),
                            ("en", ("item 12", "item 13", "III.1, V.2", "each recipient or user", "III.2, III.4")),
                            ("ja", ("第 12 項", "第 13 項", "III.1 条、第 V.2", "受領者または利用者", "III.2 条、第 III.4"))):
            got = h3license.points(lang)
            self.assertEqual(len(got), 10, lang)
            label, person, access, recipient, files = marks
            for line, needles in zip(got, (("I.3",), ("V.4",), (label,), (person,), ("IV.2", "IV.1"), (access, recipient),
                                           ("V.5",), (files, "Copyright © 2026 MiniMax"), ("V.3", "MiniMax H3 Works"
                                           if lang != "en" else "the Works"), ("Exhibit A",))):
                for needle in needles:
                    self.assertIn(needle, line, lang)
        self.assertEqual(h3license.points("ko"), h3license.points("en"))

    def test_an_older_skill_record_is_moved_to_the_shared_place(self):
        old = Path(os.environ["H3MAC_HOME"]) / "license-accepted.json"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text(json.dumps({"sha256": h3license.SHA256, "method": "tty", "accepted_at": "then"}), encoding="utf-8")
        self.addCleanup(old.unlink)
        before = old.read_bytes()
        record = self.ensure()  # no flag, no terminal: the old record counts
        self.assertEqual((record["via"], record["moved_from"], record["accepted_at"]), ("tty", str(old), "then"))
        self.assertNotIn("method", self.saved())
        self.assertEqual(self.saved()["via"], "tty")
        self.assertEqual(old.read_bytes(), before)  # read, never written
        self.assertEqual(self.fetched, [])

    def test_one_record_per_user_shared_with_the_engine(self):
        self.assertEqual(h3license.record_path({"MINIMAX_H3_LICENSE_RECORD": "/x/r.json"}), Path("/x/r.json"))
        self.assertEqual(h3license.record_path({"XDG_CONFIG_HOME": "/c"}),
                         Path("/c/minimax-h3-mlx/license-accepted.json"))
        self.assertEqual(h3license.record_path({}),
                         Path.home() / ".config" / "minimax-h3-mlx" / "license-accepted.json")


class Setup(unittest.TestCase):
    def setUp(self):
        import h3mac
        self.h3mac = h3mac
        self.home = Path(tempfile.mkdtemp())
        for name, value in (("MODELS", self.home / "models"), ("LICENSE_TEXT", self.home / "models" / "L")):
            patcher = mock.patch.object(h3mac, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_setup_runs_the_licence_step_before_the_engine_or_any_weight(self):
        h3mac, calls = self.h3mac, []
        with mock.patch.object(h3mac, "uv_exe", return_value="uv"), \
                mock.patch.object(h3mac.sys, "platform", "darwin"), \
                mock.patch.object(h3mac.os, "uname", return_value=mock.Mock(machine="arm64")), \
                mock.patch.object(h3mac, "install_engine", side_effect=lambda: calls.append("engine")), \
                mock.patch.object(h3mac, "sh", side_effect=lambda *a, **k: calls.append("sh")), \
                mock.patch.object(h3mac.h3license, "ensure", side_effect=SystemExit(65)) as gate, \
                mock.patch("builtins.print"):
            with self.assertRaises(SystemExit):
                h3mac.setup(mock.Mock(accept_license=False))
        self.assertEqual(calls, [])
        self.assertEqual(gate.call_args.kwargs["license_path"], h3mac.LICENSE_TEXT)
        self.assertIs(gate.call_args.kwargs["accept"], False)
        self.assertIs(gate.call_args.kwargs["existing"], False)  # nothing under models/ yet
        self.assertIs(gate.call_args.kwargs["ask"], True)
        with mock.patch.object(h3mac.h3license, "ensure") as gate:
            h3mac.licence()  # what the weight builders call
        self.assertIs(gate.call_args.kwargs["ask"], False)

    def put(self, rel, data=b"x"):
        path = self.h3mac.MODELS / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_folders_licence_text_and_configs_are_not_an_install(self):
        h3mac = self.h3mac
        folder, _repo, _rev, _inc, must = h3mac.ASSETS[0]
        for f in must + ["LICENSE"]:  # the licence step itself writes LICENSE before anyone accepted
            self.put(f"{folder}/{f}", b"{}")
        self.put(f"{h3mac.TE4}/quant_config.json", b"{}")  # a store's config without its weights
        self.put(f"{folder}/FL2VA/text_encoder/empty.safetensors", b"")
        self.assertFalse(h3mac.existing_install())

    def test_weight_files_or_a_built_store_make_it_an_existing_install(self):
        h3mac = self.h3mac
        int8 = h3mac.ASSETS[1][0]
        for files in ([f"MiniMax-H3/FL2VA/text_encoder/model-00001-of-00004.safetensors"],
                      [f"{int8}/quant_config.json", f"{int8}/model-00001.safetensors"],
                      [f"{h3mac.TE4}/quant_config.json", f"{h3mac.TE4}/model.safetensors"]):
            shutil.rmtree(h3mac.MODELS, ignore_errors=True)
            for f in files:
                self.put(f)
            self.assertTrue(h3mac.existing_install(), files)
        with mock.patch.object(h3mac.h3license, "ensure") as gate:
            h3mac.licence()
        self.assertIs(gate.call_args.kwargs["existing"], True)

    def test_weights_there_no_terminal_no_flag_goes_on_and_records_it(self):
        h3mac = self.h3mac
        self.put("MiniMax-H3/FL2VA/text_encoder/model-00001-of-00004.safetensors")
        rec_path = self.home / "cfg" / "license-accepted.json"
        env = {k: v for k, v in os.environ.items() if k not in h3license.ACCEPT_ENVS}
        env[h3license.RECORD_ENV] = str(rec_path)
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(h3license.urllib.request, "urlopen", side_effect=OSError("offline")), \
                mock.patch.object(sys, "stdin", io.StringIO("")), \
                mock.patch("builtins.print"):
            record = h3mac.licence()
        self.assertEqual(record["via"], "existing-install")
        self.assertEqual(json.loads(rec_path.read_text(encoding="utf-8"))["via"], "existing-install")
        self.assertEqual(stat.S_IMODE(rec_path.stat().st_mode), 0o600)

    def test_the_weight_builders_a_pin_flow_runs_alone_take_the_licence_step_first(self):
        h3mac, calls = self.h3mac, []
        import h3mac_audio
        with mock.patch.object(h3mac, "licence", side_effect=lambda **k: calls.append("licence")), \
                mock.patch.object(h3mac, "sh", side_effect=lambda *a, **k: calls.append("sh")), \
                mock.patch.object(h3mac, "tts_q4_ready", return_value=False), \
                mock.patch.object(h3mac, "ref_ready", return_value=True), \
                mock.patch.object(h3mac, "read_manifest", return_value={}), \
                mock.patch.object(h3mac, "tree_mismatches", return_value=[]), \
                mock.patch.object(h3mac_audio, "ref_w8a8_wanted", return_value=True), \
                mock.patch.object(h3mac_audio, "ref_w8a8_ready", return_value=False), \
                mock.patch("shutil.rmtree") as rmtree, \
                mock.patch("shutil.disk_usage", return_value=mock.Mock(free=31e9)) as disk, \
                mock.patch("builtins.print"):
            h3mac.build_tts_q4()
            self.assertEqual(calls[:2], ["licence", "sh"])
            calls.clear()
            h3mac_audio.build_ref_w8a8(h3mac)
            self.assertEqual(calls[:2], ["licence", "sh"])
            calls.clear()
            disk.return_value.free = 24e9    # both are skipped with a message, setup goes on
            h3mac.build_tts_q4()
            h3mac_audio.build_ref_w8a8(h3mac)
            self.assertEqual(calls, ["licence", "licence"])
        self.assertTrue(rmtree.called)  # stubbed: the real store folders are never touched

    def test_setup_takes_the_flag(self):
        h3mac = self.h3mac
        with mock.patch.object(sys, "argv", ["h3mac.py", "setup", "--accept-license"]), \
                mock.patch.object(h3mac, "setup") as setup:
            h3mac.main()
        self.assertTrue(setup.call_args.args[0].accept_license)

    def test_the_pinned_text_is_the_one_beside_the_pinned_weights(self):
        h3mac = self.h3mac
        self.assertEqual(h3mac.ASSETS[0][1], h3license.REPO)
        self.assertEqual(h3mac.ASSETS[0][2], h3license.REVISION)
        self.assertEqual(Path(h3mac.HOME / "models" / "MiniMax-H3" / "LICENSE").name, "LICENSE")
        self.assertIn(h3license.REVISION, h3license.URL)


class Colab(unittest.TestCase):
    def test_h3run_takes_the_licence_step_before_any_gpu_or_download(self):
        import h3run
        m = {"jobs": [{"id": "a", "type": "image"}]}
        with mock.patch.object(h3run, "load_manifest", return_value=(m, Path("."))), \
                mock.patch.object(h3run, "skip_finished", side_effect=lambda m, b, f: m), \
                mock.patch.object(h3run.h3license, "ensure", side_effect=SystemExit(65)) as gate, \
                mock.patch.object(h3run, "token_ok") as login, mock.patch.object(h3run, "colab") as colab, \
                mock.patch("builtins.print"), self.assertRaises(SystemExit):
            h3run.run(mock.Mock(manifest="m.json", gpu="L4", force=False, with_pictures=False, confirmed=True,
                                accept_license=False))
        self.assertIs(gate.call_args.kwargs["accept"], False)
        self.assertFalse(login.called or colab.called)
        self.assertFalse(gate.call_args.kwargs.get("ask"))  # a run never asks somebody whose install is known
        with mock.patch.object(h3run, "load_manifest", return_value=(m, Path("."))), \
                mock.patch.object(h3run, "skip_finished", side_effect=lambda m, b, f: m), \
                mock.patch.object(h3run.h3license, "ensure", return_value={"sha256": h3license.SHA256}) as gate, \
                mock.patch.object(h3run, "token_ok", return_value=False), \
                mock.patch("builtins.print"), self.assertRaises(SystemExit):
            h3run.run(mock.Mock(manifest="m.json", gpu="L4", force=False, with_pictures=False, confirmed=True,
                                accept_license=True))
        self.assertIs(gate.call_args.kwargs["accept"], True)
        self.assertEqual(m["license_sha256"], h3license.SHA256)  # what the VM side checks before downloading

    def test_h3run_takes_the_flag(self):
        import h3run
        with mock.patch.object(sys, "argv", ["h3run.py", "run", "m.json", "--accept-license"]), \
                mock.patch.object(h3run, "run") as run:
            h3run.main()
        self.assertTrue(run.call_args.args[0].accept_license)

    def test_the_vm_side_downloads_nothing_without_the_accepted_sha256(self):
        sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "remote"))
        import remote_job
        self.assertEqual(remote_job.LICENSE_SHA256, h3license.SHA256)
        job = Path(tempfile.mkdtemp())
        (job / "manifest.json").write_text(json.dumps({"jobs": []}), encoding="utf-8")
        with mock.patch.multiple(remote_job, JOB=job, OUT=job / "out", STATUS=job / "status.json", LOCAL_TEST=False), \
                mock.patch.object(remote_job, "install") as install, \
                mock.patch.object(remote_job, "download") as download:
            with self.assertRaises(RuntimeError):
                remote_job.main()
            self.assertFalse(install.called or download.called)
            (job / "manifest.json").write_text(json.dumps({"jobs": [], "license_sha256": h3license.SHA256}),
                                               encoding="utf-8")
            with mock.patch.object(remote_job, "start_comfy"):
                remote_job.main()
            self.assertTrue(install.called and download.called)


class Local(unittest.TestCase):
    def test_h3local_setup_calls_it_existing_when_some_model_is_there(self):
        import h3local
        comfy = mock.Mock(up=True, custom_nodes=Path("/n"), models=Path("/m"))
        comfy.has_model.side_effect = lambda folder, f: f.endswith(".safetensors") and "vae" in f
        args = mock.Mock(with_pictures=False, accept_license=False, official_only=False, with_official=False)
        with mock.patch.object(h3local, "Comfy", return_value=comfy), \
                mock.patch.object(h3local.h3license, "ensure", side_effect=SystemExit(65)) as gate, \
                mock.patch("builtins.print"), self.assertRaises(SystemExit):
            h3local.setup(args)
        self.assertIs(gate.call_args.kwargs["existing"], True)
        self.assertIs(gate.call_args.kwargs["ask"], True)
        comfy.has_model.side_effect = lambda folder, f: False
        with mock.patch.object(h3local, "Comfy", return_value=comfy), \
                mock.patch.object(h3local.h3license, "ensure", side_effect=SystemExit(65)) as gate, \
                mock.patch("builtins.print"), self.assertRaises(SystemExit):
            h3local.setup(args)
        self.assertIs(gate.call_args.kwargs["existing"], False)

    def test_h3local_takes_the_node_version_the_graphs_are_written_for(self):
        import h3local
        import remote_job
        name = "ComfyUI-H3-Motion-Context"
        with tempfile.TemporaryDirectory() as t:
            pack, other = Path(t, name), Path(t, "other")
            with mock.patch.object(remote_job.subprocess, "run") as ran:
                h3local.git_clone(name, "https://x/pack", pack)
                h3local.git_clone("other", "https://x/other", other)
            said = [" ".join(c.args[0]) for c in ran.call_args_list]
            self.assertTrue(any("fetch" in s and s.endswith(remote_job.NODE_COMMITS[name]) for s in said), said)
            self.assertIn(f"git clone --depth 1 https://x/other {other}", said)

            def no_network(cmd, **kw):
                if "init" in cmd:
                    pack.mkdir()
                if "fetch" in cmd:
                    raise subprocess.CalledProcessError(128, cmd)
            with mock.patch.object(remote_job.subprocess, "run", side_effect=no_network), self.assertRaises(subprocess.CalledProcessError):
                h3local.git_clone(name, "https://x/pack", pack)
            self.assertFalse(pack.exists())    # else the next setup would take it for installed


if __name__ == "__main__":
    unittest.main()
