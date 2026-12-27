# -*- coding: utf-8 -*-
"""h3ui.py without a browser: form -> manifest job for every kind, and the HTTP guards (Host, Origin, JSON only,
licence, consent, LAN token, Range, file paths). The browser run is tests/e2e_ui.py.

  uv run --no-project --python 3.12 python -m unittest tests.test_h3ui
"""
import contextlib
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake_h3mac"
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
sys.path.insert(0, str(FAKE))
import h3jobs  # noqa: E402
import h3license  # noqa: E402
import h3ui  # noqa: E402
import make_media  # noqa: E402

MEDIA = make_media.make(Path(tempfile.mkdtemp(prefix="h3media-")))
RUNNER = [sys.executable, "-I", str(FAKE / "fake_h3mac.py")]
P = "A red fox trots through fresh snow at dawn, soft golden light, slow tracking shot."


def files_from(d):
    return lambda field: [str(MEDIA / n) for n in d.get(field, [])]


class Forms(unittest.TestCase):
    def build(self, kind, form, files=None, **kw):
        return h3ui.build_job(kind, dict({"prompt": P}, **form), files_from(files or {}), **kw)

    def test_every_kind(self):
        j, v = self.build("text", {"seconds": 5, "seed": "7"})
        self.assertEqual((j["type"], j["mode"], j["seconds"], j["seed"], v), ("video", "text", 5.0, 7, False))
        j, v = self.build("frames", {}, {"first": ["pic.png"]})
        self.assertEqual((j["mode"], j["aspect"], "last" in j), ("frames", "auto", False))
        j, v = self.build("ref", {}, {"inputs": ["ref.png", "ref.mp4", "voice.wav"]})
        self.assertEqual((j["mode"], len(j["inputs"]), v), ("ref", 3, True))   # reference audio is a voice
        j, v = self.build("extend", {}, {"extend": ["clip.mp4"]})
        self.assertEqual((j["mode"], j["extend"].endswith("clip.mp4"), v), ("ref", True, True))
        self.assertTrue(self.build("ref", {}, {"inputs": ["ref.mp4"]})[1])      # a video's sound is taken along
        for kind, field in (("ref", "inputs"), ("extend", "extend")):
            self.assertFalse(self.build(kind, {}, {field: ["ref.mp4"]}, sounding=lambda p: False)[1])
        self.assertFalse(self.build("ref", {}, {"inputs": ["ref.png"]})[1])
        j, v = self.build("drive", {}, {"drive_audio": ["voice.wav"], "inputs": ["ref.png"]})
        self.assertEqual((j["mode"], "seconds" in j, v), ("ref", False, True))  # length = the recording
        j, v = self.build("drive", {}, {"drive_audio": ["voice.wav"]})
        self.assertEqual(j["mode"], "text")
        j, v = self.build("tts", {"lead_in": False}, {"voices": ["voice.wav"]})
        self.assertEqual((j["type"], j["lead_in"], "seconds" in j, v), ("tts", False, False, True))
        j, v = self.build("tts", {})
        self.assertFalse(v)
        j, v = self.build("image", {"size": "1K"}, {"inputs": ["pic.png"]})
        self.assertEqual((j["type"], j["size"], j["aspect"]), ("image", "1K", "auto"))
        json.dumps(j)  # plain JSON (paths as strings)

    def test_h3mac_plans_what_every_form_makes(self):
        """The real `h3mac.py plan` on the job of every kind: a field that the page writes and the skill no longer reads, or
        names otherwise, would stop the job here. This home has no weights: the reasons to skip are about them."""
        forms = {"text": ({"seconds": 5, "seed": "7"}, {}), "frames": ({"seconds": 5}, {"first": ["pic.png"], "last": ["ref.png"]}),
                 "ref": ({"seconds": 5}, {"inputs": ["ref.png", "ref.mp4", "voice.wav"]}),
                 "extend": ({"seconds": 5}, {"extend": ["clip.mp4"], "inputs": ["ref.png"]}),
                 "drive": ({}, {"drive_audio": ["voice.wav"], "inputs": ["ref.png"]}),
                 "tts": ({"lead_in": False, "seconds": 5}, {"voices": ["voice.wav"]}), "image": ({"size": "1K"}, {"inputs": ["pic.png"]})}
        self.assertEqual(set(forms), set(h3ui.KINDS))
        with tempfile.TemporaryDirectory(prefix="h3ui-plan-") as home:
            jobs = [dict(self.build(kind, *f)[0], id=kind) for kind, f in forms.items()]
            Path(home, "manifest.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
            p = subprocess.run([sys.executable, "-I", str(ROOT / "h3-multimodal-colab" / "scripts" / "h3mac.py"), "plan", str(Path(home, "manifest.json"))],
                               capture_output=True, text=True, timeout=120, env=dict(os.environ, H3MAC_HOME=home))
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
            rows = {r["id"]: r for r in json.loads(p.stdout)["jobs"]}
        self.assertEqual(set(rows), set(forms))
        for kind in ("text", "frames"):
            self.assertNotIn("skip", rows[kind])
            self.assertGreater(rows[kind]["estimate_s"], 20)  # M6 four minutes, M5 Ultra 48 s
        for kind in ("ref", "extend", "drive", "tts", "image"):
            self.assertRegex(rows[kind]["skip"], "setup")

    def test_a_video_with_an_audio_track_has_sound(self):
        silent = MEDIA / "silent.mp4"
        subprocess.run([make_media.ffmpeg(), "-y", "-loglevel", "error", "-i", str(MEDIA / "ref.mp4"), "-an", "-c", "copy",
                        str(silent)], check=True)
        self.addCleanup(silent.unlink)
        self.assertTrue(h3jobs.has_sound(MEDIA / "ref.mp4"))
        self.assertFalse(h3jobs.has_sound(silent))
        self.assertTrue(h3jobs.has_sound(MEDIA / "gone.mp4"))                    # not readable: ask
        self.assertTrue(h3jobs.has_sound("a\0b.mp4"))
        store = h3jobs.Store(MEDIA / "store", runner=RUNNER)
        loop = store.jobs_dir / "loop.mp4"
        loop.parent.mkdir(parents=True, exist_ok=True)
        loop.symlink_to(loop)
        self.assertFalse(store.made_here(loop) or store.made_here("a\0b.mp4"))

    def test_another_address_needs_lan_mode(self):
        for host in ("0.0.0.0", "192.0.2.10", "::"):
            with self.assertRaises(SystemExit) as stop:
                h3ui.serve(host=host)
            self.assertIn("--lan", str(stop.exception.code))

    def test_refusals(self):
        bad = [("text", {"prompt": ""}, {}), ("text", {"seconds": 30}, {}), ("text", {"seed": "x"}, {}),
               ("text", {"aspect": "2:1"}, {}), ("text", {"resolution": "1080P"}, {}),
               ("frames", {}, {}), ("frames", {}, {"first": ["voice.wav"]}),
               ("ref", {}, {"inputs": ["voice.wav"]}), ("extend", {}, {}), ("drive", {}, {}),
               ("tts", {}, {"voices": ["voice.wav"] * 4}), ("image", {}, {"inputs": ["pic.png"] * 9}),
               ("image", {"size": "8K"}, {}), ("nope", {}, {})]
        for kind, form, files in bad:
            with self.subTest(kind=kind, form=form):
                with self.assertRaises(h3ui.Refuse):
                    self.build(kind, form, files)

    def test_qr_svg(self):
        svg = h3ui.qr_svg("http://192.0.2.10:7865/?t=example")
        self.assertTrue(svg.startswith("<svg") and "<path" in svg)
        self.assertIn("\x1b[30;47m", h3ui.qr_terminal("http://192.0.2.10:7865/"))


class Http(unittest.TestCase):
    lan, bind = False, None

    @classmethod
    def setUpClass(cls):
        cls.home = Path(tempfile.mkdtemp(prefix="h3ui-home-"))
        os.environ.update(FAKE_H3_MEDIA=str(MEDIA), FAKE_H3_STEP="0.05",
                          MINIMAX_H3_LICENSE_RECORD=str(cls.home / "license-accepted.json"),
                          H3MAC_HOME=str(cls.home / "older"), H3MAC_ACCEPT_LICENSE="", MINIMAX_H3_ACCEPT_LICENSE="")
        cls.store = h3jobs.Store(cls.home, runner=RUNNER, poll=0.05)
        cls.app = h3ui.App(cls.store, lan=cls.lan)
        cls.srv = h3ui.make_server(cls.app, cls.bind or ("0.0.0.0" if cls.lan else "127.0.0.1"), cls.free_port())
        cls.store.start_worker()
        threading.Thread(target=cls.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        cls.host = f"127.0.0.1:{cls.app.port}"

    @staticmethod
    def free_port():
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        return p

    @classmethod
    def tearDownClass(cls):
        cls.store.stop()
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.home, ignore_errors=True)

    def req(self, method, path, body=None, headers=None, host=None, addr="127.0.0.1"):
        c = http.client.HTTPConnection(addr, self.app.port, timeout=10)
        h = {"Host": host or self.host}
        if method not in ("GET", "HEAD"):
            h["Origin"] = f"http://{host or self.host}"
        if isinstance(body, dict):
            body = json.dumps(body)
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        c.request(method, path, body=body, headers={k: v for k, v in h.items() if v is not None})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r, data


class LocalServer(Http):
    def test_host_and_origin(self):
        self.assertEqual(self.req("GET", "/api/state")[0].status, 200)
        self.assertEqual(self.req("GET", "/api/state", host="attacker.example:80")[0].status, 421)
        r, _ = self.req("POST", "/api/license/accept", {}, headers={"Origin": "http://attacker.example"})
        self.assertEqual(r.status, 403)
        r, _ = self.req("POST", "/api/license/accept", {}, headers={"Origin": None})
        self.assertEqual(r.status, 403)
        r, _ = self.req("POST", "/api/license/accept", "{}", headers={"Content-Type": "text/plain"})
        self.assertEqual(r.status, 415)                                   # no cross-site simple form posts
        r, data = self.req("GET", "/")
        self.assertIn(b"MiniMax H3", data)
        self.assertIn("default-src 'self'", r.getheader("Content-Security-Policy"))

    def test_a_refused_body_never_becomes_the_next_request(self):
        import socket
        inner = (f"POST /api/license/accept HTTP/1.1\r\nHost: {self.host}\r\nOrigin: http://{self.host}\r\n"
                 "Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}")
        record = Path(os.environ["MINIMAX_H3_LICENSE_RECORD"])
        record.unlink(missing_ok=True)
        for first, host, origin, extra in (
                ("POST /api/jobs", self.host, "http://attacker.example", ""),
                ("POST /api/jobs", "attacker.example", "http://attacker.example", ""),
                ("POST /api/license/accept", self.host, f"http://{self.host}", "Content-Type: text/plain\r\n"),
                ("POST /no/such/page", self.host, f"http://{self.host}", ""),
                ("PUT /api/uploads", self.host, f"http://{self.host}", ""),
                ("GET /api/state", self.host, "http://attacker.example", ""),
                ("HEAD /", "attacker.example", "http://attacker.example", "")):
            with self.subTest(first, host=host, origin=origin):
                with socket.create_connection(("127.0.0.1", self.app.port), timeout=10) as s:
                    s.sendall((f"{first} HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\n{extra}"
                               f"Content-Length: {len(inner)}\r\n\r\n{inner}").encode())
                    got = b""
                    try:
                        while chunk := s.recv(65536):
                            got += chunk
                    except ConnectionResetError:
                        pass
                self.assertEqual(got.count(b"HTTP/1.1 "), 1, got[:400])
                self.assertIn(b"Connection: close", got)
                self.assertFalse(record.exists())
        self.assertIsNone(self.req("GET", "/")[0].getheader("Connection"), "a plain GET keeps the connection")

    def state(self):
        return json.loads(self.req("GET", "/api/state")[1])["license"]

    def test_the_licence_switch_or_an_older_record_counts(self):
        record = Path(os.environ["MINIMAX_H3_LICENSE_RECORD"])
        record.unlink(missing_ok=True)
        self.assertFalse(self.state()["accepted"])
        with mock.patch.dict(os.environ, H3MAC_ACCEPT_LICENSE="1"):
            r, data = self.req("POST", "/api/jobs", {"kind": "text", "form": {"prompt": P}})
            self.assertEqual(r.status, 201, data)
            self.assertTrue(self.state()["accepted"])
        self.assertEqual(json.loads(record.read_text())["via"], "env")
        jid = json.loads(data)["id"]
        self.store.wait_job(jid, 20)
        record.unlink()
        self.assertEqual(self.req("POST", f"/api/jobs/{jid}/rerun", {})[0].status, 403)
        older = self.home / "older" / "license-accepted.json"
        older.parent.mkdir()
        older.write_text(json.dumps({"sha256": h3license.SHA256, "method": "tty", "accepted_at": "then"}))
        self.addCleanup(older.unlink)
        self.assertEqual(self.req("POST", f"/api/jobs/{jid}/rerun", {})[0].status, 201)
        self.assertEqual(json.loads(record.read_text())["accepted_at"], "then")

    def test_an_existing_install_is_asked_once_and_never_refused(self):
        record = Path(os.environ["MINIMAX_H3_LICENSE_RECORD"])
        record.write_text(json.dumps({"sha256": h3license.SHA256, "via": "existing-install", "accepted_at": "then"}))
        self.assertFalse(self.state()["accepted"])                        # the page shows the terms
        self.assertEqual(self.req("POST", "/api/jobs", {"kind": "text", "form": {"prompt": P}})[0].status, 201)
        self.assertEqual(self.req("POST", "/api/license/accept", {})[0].status, 200)
        self.assertTrue(self.state()["accepted"])
        self.assertEqual(json.loads(record.read_text())["via"], "ui")

    def test_an_acceptance_that_cannot_be_saved_says_so(self):
        (self.home / "blocked").write_text("a file where the folder should be")
        with mock.patch.dict(os.environ, MINIMAX_H3_LICENSE_RECORD=str(self.home / "blocked" / "record.json")):
            r, data = self.req("POST", "/api/license/accept", {})
            self.assertEqual((r.status, json.loads(data)["error"]), (500, "license_record"))
            self.assertIn("MINIMAX_H3_LICENSE_RECORD", json.loads(data)["message"])

    def test_licence_then_consent_then_a_job(self):
        h3license.record_path().unlink(missing_ok=True)
        r, data = self.req("POST", "/api/jobs", {"kind": "text", "form": {"prompt": P}})
        self.assertEqual((r.status, json.loads(data)["error"]), (403, "license_required"))
        self.assertEqual(self.req("POST", "/api/license/accept", {})[0].status, 200)
        r, data = self.req("PUT", "/api/uploads?name=my%20voice.wav", (MEDIA / "voice.wav").read_bytes(),
                           headers={"Content-Type": "application/octet-stream"})
        self.assertEqual(r.status, 201)
        up = json.loads(data)
        self.assertEqual((up["name"], up["media"]), ("my_voice.wav", "audio"))
        body = {"kind": "tts", "form": {"prompt": "An adult woman says: 你好。"}, "uploads": {"voices": [up["upload"]]}}
        r, data = self.req("POST", "/api/jobs", body)
        self.assertEqual((r.status, json.loads(data)["error"]), (403, "consent_required"))
        r, data = self.req("POST", "/api/jobs", dict(body, consent=True))
        self.assertEqual(r.status, 201, data)
        rec = json.loads(data)
        self.assertEqual(rec["consent"]["voice"], True)
        self.assertFalse((self.store.uploads / up["upload"]).exists())   # copied into the job, staging removed
        done = self.store.wait_job(rec["id"], 20)
        self.assertEqual(done["status"], "done")
        f = done["result"][rec["id"]]["file"]
        r, data = self.req("GET", f"/files/{rec['id']}/out/{f}", headers={"Range": "bytes=0-9"})
        self.assertEqual((r.status, len(data), r.getheader("Accept-Ranges")), (206, 10, "bytes"))
        r, _ = self.req("GET", f"/files/{rec['id']}/out/{f}", headers={"Range": "bytes=99999999-"})
        self.assertEqual(r.status, 416)
        r, data = self.req("GET", f"/files/{rec['id']}/out/{f}", headers={"Range": "bytes=-4"})
        self.assertEqual((r.status, len(data)), (206, 4))
        for bad in (f"/files/{rec['id']}/out/..%2Fjob.json", f"/files/{rec['id']}/../job.json", "/files/x/out/a.mp4",
                    f"/files/{rec['id']}/out/.thumb-x.jpg"):
            self.assertEqual(self.req("GET", bad)[0].status, 404, bad)

    def test_uploads_are_checked(self):
        r, _ = self.req("PUT", "/api/uploads?name=run.sh", b"echo", headers={"Content-Type": "application/octet-stream"})
        self.assertEqual(r.status, 415)
        r, _ = self.req("PUT", "/api/uploads?name=a.png", b"x", headers={"Content-Length": str(h3ui.MAX_UPLOAD + 1)})
        self.assertEqual(r.status, 413)
        self.assertEqual(self.req("GET", "/api/qr.svg")[0].status, 404)    # no LAN mode, no QR


@unittest.skipIf(h3ui.lan_address() == "127.0.0.1", "no network interface to test LAN mode on")
class OpenServer(Http):
    """However the server came to listen on every interface: without LAN mode no other device gets anything."""
    bind = "0.0.0.0"

    def test_other_devices_are_refused(self):
        ip = h3ui.lan_address()
        for method, path, body in (("GET", "/api/state", None), ("GET", "/api/jobs", None), ("GET", "/", None),
                                   ("POST", "/api/license/accept", {}), ("POST", "/api/jobs", {"kind": "text", "form": {"prompt": P}})):
            for headers in ({}, {"Cookie": "h3t="}, {"Cookie": "h3t=None"}, {"X-H3-Token": "None"}):
                with self.subTest(path, **headers):
                    self.assertEqual(self.req(method, path, body, headers=headers, addr=ip)[0].status, 401)
        self.assertFalse(Path(os.environ["MINIMAX_H3_LICENSE_RECORD"]).exists())
        self.assertEqual(self.req("GET", "/api/state")[0].status, 200)


@unittest.skipIf(h3ui.lan_address() == "127.0.0.1", "no network interface to test LAN mode on")
class LanServer(Http):
    lan = True

    def test_the_chosen_address_is_the_one_in_the_qr_code(self):
        app = h3ui.App(self.store, lan=True, host="192.0.2.7", port=8199)
        self.assertTrue(app.lan_url.startswith("http://192.0.2.7:8199/?t="))
        self.assertIn("192.0.2.7:8199", app.allowed_hosts())
        app = h3ui.App(self.store, lan=True, host="My-Mac.local", port=8199)
        self.assertTrue(app.lan_url.startswith("http://my-mac.local:8199/?t="))
        self.assertIn("my-mac.local:8199", app.allowed_hosts())  # what a browser sends for it

    def test_every_interface_puts_this_macs_address_in_the_qr_code(self):
        for host in (None, "0", "0.0.0.0"):
            seen = []

            def ready(app, srv):
                seen.append((app.lan_ip, srv.server_address[0]))
                srv.serve_forever = lambda **_: None

            with self.subTest(host), contextlib.redirect_stdout(io.StringIO()):
                h3ui.serve(host=host, lan=True, store=h3jobs.Store(MEDIA / "every", runner=RUNNER), ready=ready)
                self.assertEqual(seen, [(h3ui.lan_address(), "0.0.0.0")])

    def test_other_devices_need_the_token(self):
        ip = self.app.lan_ip
        lan_host = f"{ip}:{self.app.port}"
        r, _ = self.req("GET", "/api/state", host=lan_host, addr=ip)
        self.assertEqual(r.status, 401)
        r, _ = self.req("GET", "/api/state", host=lan_host, addr=ip, headers={"Cookie": "h3t=wrong"})
        self.assertEqual(r.status, 401)
        r, _ = self.req("GET", "/?t=" + self.app.token, host=lan_host, addr=ip)
        self.assertEqual((r.status, r.getheader("Location")), (303, "/"))
        cookie = r.getheader("Set-Cookie")
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        r, _ = self.req("GET", "/api/state", host=lan_host, addr=ip, headers={"Cookie": cookie.split(";")[0]})
        self.assertEqual(r.status, 200)
        self.assertEqual(self.req("GET", "/api/state")[0].status, 200)    # this Mac itself needs no token
        r, data = self.req("GET", "/api/qr.svg")
        self.assertEqual(r.status, 200)
        self.assertTrue(data.startswith(b"<svg"))
        r, _ = self.req("GET", "/api/qr.svg", host=lan_host, addr=ip, headers={"Cookie": cookie.split(";")[0]})
        self.assertEqual(r.status, 404)                                   # the QR (with the token) stays on this Mac


del Http


def tearDownModule():
    shutil.rmtree(MEDIA, ignore_errors=True)

if __name__ == "__main__":
    unittest.main()
