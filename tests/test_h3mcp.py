# -*- coding: utf-8 -*-
"""`h3mac.py mcp` as a scripted stdio client sees it, against the fake runner: both protocol eras, every tool,
the licence and voice-consent gates, cancel, and a stdout that carries nothing but JSON-RPC.

  uv run --no-project --python 3.12 python -m unittest tests.test_h3mcp
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake_h3mac"
H3MAC = ROOT / "h3-multimodal-colab" / "scripts" / "h3mac.py"
sys.path.insert(0, str(FAKE))
import make_media  # noqa: E402

MEDIA = make_media.make(Path(tempfile.mkdtemp(prefix="h3media-")))
RUNNER = [sys.executable, "-I", str(FAKE / "fake_h3mac.py")]
FOX = {"id": "fox", "type": "video", "mode": "text", "seconds": 5, "aspect": "16:9", "resolution": "480P", "seed": 3,
       "prompt": "A red fox trots through fresh snow at dawn, soft golden light, slow tracking shot, quiet wind."}
MODERN_META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
               "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "1"},
               "io.modelcontextprotocol/clientCapabilities": {}}


class Client:
    def __init__(self, home, modern=False, **extra):
        env = dict(os.environ, H3MAC_HOME=str(home), H3UI_RUNNER=json.dumps(RUNNER), FAKE_H3_MEDIA=str(MEDIA),
                   FAKE_H3_STEP="0.05", MINIMAX_H3_LICENSE_RECORD=str(Path(home) / "license-accepted.json"),
                   H3MAC_ACCEPT_LICENSE="", MINIMAX_H3_ACCEPT_LICENSE="")
        env.update(extra)
        self.p = subprocess.Popen([sys.executable, "-I", str(H3MAC), "mcp"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        self.modern, self.n, self.lines = modern, 0, []
        self.replies, self.cv = {}, threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self.p.stderr.read, daemon=True).start()

    def _read(self):
        for raw in self.p.stdout:
            self.lines.append(raw)
            msg = json.loads(raw)                      # every stdout line must be JSON
            with self.cv:
                self.replies[msg.get("id")] = msg
                self.cv.notify_all()

    def request(self, method, params=None, timeout=30):
        self.n += 1
        params = dict(params or {})
        if self.modern:
            params["_meta"] = MODERN_META
        self.p.stdin.write((json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n").encode())
        self.p.stdin.flush()
        with self.cv:
            self.cv.wait_for(lambda: self.n in self.replies, timeout)
        return self.replies.pop(self.n)

    def notify(self, method):
        self.p.stdin.write((json.dumps({"jsonrpc": "2.0", "method": method}) + "\n").encode())
        self.p.stdin.flush()

    def tool(self, name, args=None, timeout=30):
        r = self.request("tools/call", {"name": name, "arguments": args or {}}, timeout)
        return r["result"]

    def close(self):
        self.p.stdin.close()
        self.p.wait(15)


class MCP(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="h3mcp-home-"))
        self.c = Client(self.home)
        r = self.c.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "test", "version": "1"}})
        self.assertEqual(r["result"]["protocolVersion"], "2025-06-18")
        self.assertIn("tools", r["result"]["capabilities"])
        self.c.notify("notifications/initialized")

    def tearDown(self):
        self.c.close()
        for line in self.c.lines:
            json.loads(line)

    def run_ok(self, args):
        r = self.c.tool("run", args)
        self.assertFalse(r["isError"], r["content"][0]["text"])
        return r["structuredContent"]["job_id"]

    def wait_final(self, jid):
        for _ in range(10):
            s = self.c.tool("status", {"job_id": jid, "wait_seconds": 10}, timeout=20)["structuredContent"]
            if s["final"]:
                return s
        self.fail("job did not finish")

    def test_the_licence_switch_counts_and_an_unwritable_record_does_not_stop_an_agreed_run(self):
        for n, (args, env) in enumerate((({}, {"H3MAC_ACCEPT_LICENSE": "1"}), ({"accept_license": True}, {}))):
            for blocked in (False, True):
                home = Path(tempfile.mkdtemp(prefix="h3mcp-home-"))
                record = home / "cfg" / "license-accepted.json"
                if blocked:
                    (home / "cfg").write_text("a file where the folder should be")
                c = Client(home, MINIMAX_H3_LICENSE_RECORD=str(record), **env)
                try:
                    c.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                             "clientInfo": {"name": "test", "version": "1"}})
                    c.notify("notifications/initialized")
                    r = c.tool("run", {"jobs": [FOX], **args})
                    self.assertFalse(r["isError"], r["content"][0]["text"])
                    if not blocked:
                        self.assertEqual(json.loads(record.read_text())["via"], ("env", "mcp")[n])
                    again = c.tool("run", {"jobs": [FOX]})  # the same server does not ask twice
                    self.assertFalse(again["isError"], again["content"][0]["text"])
                finally:
                    c.close()

    def test_sigterm_takes_the_record_of_this_run_along(self):
        home = Path(tempfile.mkdtemp(prefix="h3mcp-home-"))
        (home / "cfg").write_text("a file where the folder should be")
        (home / "tmp").mkdir()
        c = Client(home, MINIMAX_H3_LICENSE_RECORD=str(home / "cfg" / "record.json"), H3MAC_ACCEPT_LICENSE="1",
                   TMPDIR=str(home / "tmp"))
        c.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "test", "version": "1"}})
        c.notify("notifications/initialized")
        self.assertFalse(c.tool("run", {"jobs": [FOX]})["isError"])
        self.assertEqual(len(list((home / "tmp").glob("h3-licence-*"))), 1)
        c.p.send_signal(signal.SIGTERM)
        self.assertEqual(c.p.wait(15), 0)
        self.assertEqual(list((home / "tmp").glob("h3-licence-*")), [])

    def test_a_yes_replaces_an_existing_install_record(self):
        record = self.home / "license-accepted.json"
        sha = "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"
        record.write_text(json.dumps({"sha256": sha, "via": "existing-install", "accepted_at": "then"}))
        self.run_ok({"jobs": [FOX]})  # not refused
        self.assertEqual(json.loads(record.read_text())["via"], "existing-install")
        self.run_ok({"jobs": [FOX], "accept_license": True})
        self.assertEqual(json.loads(record.read_text())["via"], "mcp")

    def test_tools_and_a_text_job_end_to_end(self):
        names = [t["name"] for t in self.c.request("tools/list")["result"]["tools"]]
        self.assertEqual(names, ["caps", "check", "plan", "run", "status", "cancel", "results"])
        caps = self.c.tool("caps")["structuredContent"]
        self.assertTrue(caps["types"]["video"]["ok"])
        self.assertTrue(self.c.tool("check")["structuredContent"]["ok"])
        plan = self.c.tool("plan", {"jobs": [FOX]})["structuredContent"]
        self.assertEqual(plan["jobs"][0]["width"], 864)
        r = self.c.tool("run", {"jobs": [FOX]})
        self.assertTrue(r["isError"])                                  # the licence comes first
        self.assertIn("accept_license", r["content"][0]["text"])
        self.assertFalse((self.home / "license-accepted.json").exists())
        jid = self.run_ok({"jobs": [FOX], "accept_license": True})
        self.assertEqual(json.loads((self.home / "license-accepted.json").read_text())["via"], "mcp")
        s = self.wait_final(jid)
        self.assertEqual(s["status"], "done")
        res = self.c.tool("results", {"job_id": jid})["structuredContent"]
        self.assertEqual([f["file"] for f in res["files"]], ["fox.mp4"])
        self.assertTrue(Path(res["files"][0]["path"]).is_file())
        listed = self.c.tool("status")["structuredContent"]["jobs"]
        self.assertEqual(listed[0]["id"], jid)
        self.assertEqual(listed[0]["source"], "mcp")

    def test_a_manifest_path_with_relative_inputs(self):
        work = Path(tempfile.mkdtemp(prefix="h3mcp-work-"))
        (work / "inputs").mkdir()
        (work / "inputs" / "start.png").write_bytes((MEDIA / "pic.png").read_bytes())
        job = dict(FOX, id="shot", mode="frames", first="inputs/start.png")
        (work / "manifest.json").write_text(json.dumps({"jobs": [job]}), encoding="utf-8")
        self.assertEqual(self.c.tool("plan", {"manifest": str(work / "manifest.json")})["structuredContent"]["jobs"][0]["id"], "shot")
        jid = self.run_ok({"manifest": str(work / "manifest.json"), "accept_license": True})
        self.assertEqual(self.wait_final(jid)["status"], "done")
        self.assertFalse((work / "out").exists())                      # the job ran on its own copy

    def test_gates(self):
        self.run_ok({"jobs": [dict(FOX, prompt=FOX["prompt"] + " SKIPME")], "accept_license": True})
        two = [FOX, dict(FOX, id="fox2")]
        r = self.c.tool("run", {"jobs": two})
        self.assertTrue(r["isError"])
        self.assertIn("confirmed", r["content"][0]["text"])
        self.run_ok({"jobs": two, "confirmed": True})
        line = {"id": "line", "type": "tts", "prompt": "An adult woman says: 你好。", "voices": [str(MEDIA / "voice.wav")]}
        r = self.c.tool("run", {"jobs": [line]})
        self.assertTrue(r["isError"])
        self.assertIn("AUP 13", r["content"][0]["text"])
        drive = dict(FOX, id="sing", mode="ref", inputs=[str(MEDIA / "pic.png")], drive_audio=str(MEDIA / "voice.wav"))
        self.assertTrue(self.c.tool("run", {"jobs": [drive]})["isError"])
        ref_audio = dict(FOX, id="refa", mode="ref", inputs=[str(MEDIA / "pic.png"), str(MEDIA / "voice.wav")])
        self.assertTrue(self.c.tool("run", {"jobs": [ref_audio]})["isError"])
        for job in (dict(FOX, id="refv", mode="ref", inputs=[str(MEDIA / "ref.mp4")]),
                    dict(FOX, id="ext", mode="ref", extend=str(MEDIA / "clip.mp4"))):
            self.assertIn("AUP 13", self.c.tool("run", {"jobs": [job]})["content"][0]["text"])
        jid = self.run_ok({"jobs": [line], "voice_consent": True})
        self.assertEqual(self.wait_final(jid)["status"], "done")
        bad = self.c.tool("run", {"jobs": [dict(FOX, seconds=40)]})
        self.assertTrue(bad["isError"])
        self.assertIn("seconds", bad["content"][0]["text"])
        self.assertTrue(self.c.tool("results", {"job_id": "nope"})["isError"])
        self.assertEqual(self.c.request("tools/call", {"name": "nope", "arguments": {}})["error"]["code"], -32602)

    def test_cancel_a_running_job(self):
        jid = self.run_ok({"jobs": [dict(FOX, prompt=FOX["prompt"] + " SLOW")], "accept_license": True})
        for _ in range(100):
            if self.c.tool("status", {"job_id": jid})["structuredContent"]["status"] == "running":
                break
            time.sleep(0.05)
        self.c.tool("cancel", {"job_id": jid})
        self.assertEqual(self.wait_final(jid)["status"], "cancelled")


class Modern(unittest.TestCase):
    def test_discover_and_per_request_version(self):
        c = Client(Path(tempfile.mkdtemp(prefix="h3mcp-home-")), modern=True)
        try:
            d = c.request("server/discover")["result"]
            self.assertEqual(d["resultType"], "complete")
            self.assertIn("2026-07-28", d["supportedVersions"])
            self.assertEqual(d["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "h3mac")
            r = c.tool("caps")
            self.assertEqual(r["resultType"], "complete")
            self.assertFalse(r["isError"])
            c.modern = False
            c.n += 1
            msg = {"jsonrpc": "2.0", "id": c.n, "method": "tools/list",
                   "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "1900-01-01"}}}
            c.p.stdin.write((json.dumps(msg) + "\n").encode())
            c.p.stdin.flush()
            with c.cv:
                c.cv.wait_for(lambda: c.n in c.replies, 10)
            err = c.replies.pop(c.n)["error"]
            self.assertEqual(err["code"], -32022)
            self.assertEqual(err["data"]["requested"], "1900-01-01")
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
