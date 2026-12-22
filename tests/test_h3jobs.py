# -*- coding: utf-8 -*-
"""h3jobs.py (the job layer under the web UI and the MCP server) against the fake runner: queue, progress,
cancel of the whole process tree, history across a restart, re-run, the Mac's own run.lock.

  uv run --no-project --python 3.12 python -m unittest tests.test_h3jobs
"""
import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake_h3mac"
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
sys.path.insert(0, str(FAKE))
import h3jobs  # noqa: E402
import make_media  # noqa: E402

MEDIA = make_media.make(Path(tempfile.mkdtemp(prefix="h3media-")))
RUNNER = [sys.executable, "-I", str(FAKE / "fake_h3mac.py")]
PROMPT = "A red fox trots through fresh snow at dawn, soft golden light, slow tracking shot, quiet wind."


def text_job(prompt=PROMPT, **kw):
    return dict({"type": "video", "mode": "text", "prompt": prompt, "seconds": 5, "aspect": "16:9",
                 "resolution": "480P"}, **kw)


def until(pred, timeout=20.0, step=0.05):
    end = time.time() + timeout
    while time.time() < end:
        v = pred()
        if v:
            return v
        time.sleep(step)
    raise AssertionError("timed out")


class Base(unittest.TestCase):
    grace = 45.0

    def setUp(self):
        self.home = Path(tempfile.mkdtemp(prefix="h3jobs-home-"))
        os.environ.update(FAKE_H3_MEDIA=str(MEDIA), FAKE_H3_STEP="0.05")
        self.stores = []
        self.store = self.new_store()

    def new_store(self, start=True):
        s = h3jobs.Store(self.home, runner=RUNNER, grace=self.grace, poll=0.05)
        assert "fake_h3mac" in s.runner[-1] and str(s.home).startswith(tempfile.gettempdir().rstrip("/")[:4])
        self.stores.append(s)
        if start:
            s.start_worker()
        return s

    def tearDown(self):
        for s in self.stores:
            s.stop()
        for rec in self.store.list():
            if rec.get("pid") and h3jobs.alive(rec["pid"]):
                h3jobs.kill_tree(rec["pid"], grace=0.5)

    def final(self, jid, store=None, timeout=20.0):
        s = store or self.store
        return until(lambda: (lambda r: r if r["status"] in h3jobs.FINAL else None)(s.get(jid)), timeout)

    def lock_free(self):
        with open(self.home / "run.lock", "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False
            fcntl.flock(f, fcntl.LOCK_UN)
            return True


class Queue(Base):
    def test_a_job_runs_to_a_file_with_progress(self):
        rec = self.store.submit([text_job(seed=5)], "text", single=True, form={"prompt": PROMPT})
        self.assertEqual(rec["status"], "queued")
        self.assertEqual(rec["jobs"], [rec["id"]])               # out/<record id>.mp4
        done = self.final(rec["id"])
        self.assertEqual(done["status"], "done", done.get("message"))
        res = self.store.results(rec["id"])
        self.assertEqual([f["file"] for f in res["files"]], [rec["id"] + ".mp4"])
        self.assertTrue(Path(res["files"][0]["path"]).is_file())
        self.assertEqual(res["results"][rec["id"]]["seed"], 5)
        self.assertEqual(done["progress"]["job"], rec["id"])
        self.assertIn(rec["id"], done["progress"]["finished"])
        self.assertEqual(done["form"], {"prompt": PROMPT})

    def test_jobs_run_one_at_a_time_in_order(self):
        a = self.store.submit([text_job(PROMPT + " SLOW")], "text", single=True)
        b = self.store.submit([text_job(seed=2)], "text", single=True)
        until(lambda: self.store.get(a["id"])["status"] == "running")
        time.sleep(0.3)
        self.assertEqual(self.store.get(b["id"])["status"], "queued")
        self.store.cancel(a["id"])
        self.assertEqual(self.final(a["id"])["status"], "cancelled")
        self.assertEqual(self.final(b["id"])["status"], "done")

    def test_skip_and_failure_are_reported(self):
        s = self.store.submit([text_job(PROMPT + " SKIPME")], "text", single=True)
        f = self.store.submit([text_job(PROMPT + " FAILME")], "text", single=True)
        self.assertEqual(self.final(s["id"])["status"], "skipped")
        r = self.final(f["id"])
        self.assertEqual(r["status"], "error")
        self.assertIn("引擎結束碼", r["message"])

    def test_cancel_before_start(self):
        a = self.store.submit([text_job(PROMPT + " SLOW")], "text", single=True)
        b = self.store.submit([text_job()], "text", single=True)
        self.store.cancel(b["id"])
        until(lambda: self.store.get(a["id"])["status"] == "running")
        self.store.cancel(a["id"])
        self.assertEqual(self.final(b["id"])["status"], "cancelled")
        self.assertFalse((self.store.job_dir(b["id"]) / "out").exists())  # never started

    def test_a_queued_job_cancels_while_another_runs(self):
        a = self.store.submit([text_job(PROMPT + " SLOW")], "text", single=True)
        until(lambda: self.store.get(a["id"])["status"] == "running")
        b = self.store.submit([text_job()], "text", single=True)
        self.store.cancel(b["id"])
        r = self.final(b["id"], timeout=5)                         # at once, not when the slow run ends
        self.assertEqual(r["status"], "cancelled")
        self.assertEqual(self.store.get(a["id"])["status"], "running")
        self.store.cancel(a["id"])
        self.assertEqual(self.final(a["id"])["status"], "cancelled")

    def test_waits_while_another_batch_holds_the_mac(self):
        held = open(self.home / "run.lock", "w")
        fcntl.flock(held, fcntl.LOCK_EX)
        rec = self.store.submit([text_job()], "text", single=True)
        r = until(lambda: (lambda r: r if r.get("waiting") else None)(self.store.get(rec["id"])))
        self.assertEqual(r["status"], "queued")
        held.close()
        self.assertEqual(self.final(rec["id"])["status"], "done")

    def test_rerun_keeps_inputs_and_seed(self):
        job = {"type": "video", "mode": "frames", "first": str(MEDIA / "pic.png"), "prompt": PROMPT, "seconds": 5}
        rec = self.store.submit([job], "frames", single=True)
        self.final(rec["id"])
        seed = self.store.results(rec["id"])["results"][rec["id"]]["seed"]
        again = self.store.rerun(rec["id"])
        self.assertEqual(again["rerun_of"], rec["id"])
        m = json.loads((self.store.job_dir(again["id"]) / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["jobs"][0]["id"], again["id"])
        self.assertEqual(m["jobs"][0]["seed"], seed)
        self.assertTrue((self.store.job_dir(again["id"]) / m["jobs"][0]["first"]).is_file())
        self.assertEqual(self.final(again["id"])["status"], "done")
        fresh = self.store.rerun(rec["id"], same_seed=False)
        m2 = json.loads((self.store.job_dir(fresh["id"]) / "manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("seed", m2["jobs"][0])

    def test_inputs_are_copied_and_checked(self):
        with self.assertRaises(ValueError):
            self.store.submit([dict(text_job(), mode="frames", first="/nonexistent/x.png")], "frames", single=True)
        with self.assertRaises(ValueError):  # the skill's own manifest checks: seconds 2-15
            self.store.submit([text_job(seconds=40)], "text", single=True)
        with self.assertRaises(ValueError):  # a relative path needs a base folder
            self.store.submit([dict(text_job(), mode="frames", first="pic.png")], "frames", single=True)
        rec = self.store.submit([dict(text_job(), mode="frames", first="pic.png")], "frames", base=MEDIA, single=True)
        m = json.loads((self.store.job_dir(rec["id"]) / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["jobs"][0]["first"], "inputs/pic.png")
        self.assertEqual(len([p for p in self.store.jobs_dir.iterdir() if p.name.startswith(".new-")]), 0)

    def test_batch_with_an_id_reference(self):
        jobs = [{"id": "pic1", "type": "image", "prompt": "An abstract sunset gradient poster", "size": "1K"},
                {"id": "shot", "type": "video", "mode": "frames", "first": "@pic1", "prompt": PROMPT, "seconds": 5}]
        rec = self.store.submit(jobs, "batch", source="mcp")
        r = self.final(rec["id"])
        self.assertEqual(r["status"], "done")
        self.assertEqual(sorted(f["file"] for f in self.store.results(rec["id"])["files"]), ["pic1.png", "shot.mp4"])


class Cancel(Base):
    grace = 1.5

    def engine_pid(self, jid):
        f = self.store.job_dir(jid) / ".h3mac" / f"{jid}.engine.pid"
        return int(until(lambda: f.is_file() and f.read_text()))

    def test_cancel_stops_the_engine_in_its_own_session(self):
        rec = self.store.submit([text_job(PROMPT + " SLOW")], "text", single=True)
        eng = self.engine_pid(rec["id"])
        runner = self.store.get(rec["id"])["pid"]
        self.assertNotEqual(os.getpgid(eng), os.getpgid(runner))   # the engine is not in the runner's group
        until(lambda: self.store.get(rec["id"]).get("progress", {}).get("step"))
        self.store.cancel(rec["id"])
        r = self.final(rec["id"])
        self.assertEqual(r["status"], "cancelled")
        self.assertFalse(h3jobs.alive(eng))
        self.assertFalse(h3jobs.alive(runner))
        self.assertTrue(self.lock_free())
        self.assertIn("中斷", r["result"][rec["id"]]["error"])  # h3mac.py's own clean stop wrote results.json

    def test_a_runner_that_ignores_sigterm_is_killed_with_its_engine(self):
        rec = self.store.submit([text_job(PROMPT + " HANG")], "text", single=True)
        eng = self.engine_pid(rec["id"])
        runner = self.store.get(rec["id"])["pid"]
        t0 = time.time()
        self.store.cancel(rec["id"])
        self.assertEqual(self.final(rec["id"])["status"], "cancelled")
        self.assertGreater(time.time() - t0, self.grace - 0.2)    # waited for the clean stop first
        self.assertFalse(h3jobs.alive(eng))
        self.assertFalse(h3jobs.alive(runner))
        self.assertTrue(self.lock_free())


class Restart(Base):
    def test_history_and_a_running_job_survive_a_restart(self):
        done = self.store.submit([text_job(seed=9)], "text", single=True)
        self.final(done["id"])
        slow = self.store.submit([text_job(PROMPT + " SLOW")], "text", single=True)
        until(lambda: self.store.get(slow["id"])["status"] == "running")
        pid = self.store.get(slow["id"])["pid"]
        self.store.stop()                                          # the UI process quits; the run goes on
        time.sleep(0.4)
        self.assertTrue(h3jobs.alive(pid))
        s2 = self.new_store()
        ids = [r["id"] for r in s2.list()]
        self.assertEqual(ids, [slow["id"], done["id"]])            # newest first, both kept
        until(lambda: s2.get(slow["id"]).get("reattached"))
        until(lambda: s2.is_worker)
        s2.cancel(slow["id"])
        self.assertEqual(self.final(slow["id"], s2)["status"], "cancelled")
        self.assertFalse(h3jobs.alive(pid))

    def test_a_run_that_died_with_no_worker_is_marked_interrupted(self):
        slow = self.store.submit([text_job(PROMPT + " SLOW")], "text", single=True)
        until(lambda: self.store.get(slow["id"])["status"] == "running")
        rec = self.store.get(slow["id"])
        self.store.stop()
        time.sleep(0.3)
        h3jobs.kill_tree(rec["pid"], grace=0.0)                    # SIGKILL everything while nobody watches
        s2 = self.new_store()
        r = self.final(slow["id"], s2)
        self.assertEqual(r["status"], "interrupted")

    def test_two_processes_share_one_queue(self):
        other = self.new_store(start=False)                       # an MCP server next to the UI
        rec = other.submit([text_job(seed=4)], "text", single=True, source="mcp")
        self.assertEqual(other.wait_job(rec["id"], 20)["status"], "done")
        self.assertEqual(self.store.get(rec["id"])["source"], "mcp")


class Progress(unittest.TestCase):
    def test_parse_the_lines_h3mac_prints(self):
        lines = ["這一批：Mac（preview）：影片 1 支",
                 "▶ shot01：T2VA、864x480、124 格、4 次 DiT、seed 7，估計 8 分鐘",
                 "…0.2 分鐘　正在做：shot01（載入中）",
                 "…1.4 分鐘　正在做：shot01（step 2/4 (denoise)  92.1s）",
                 "✅ shot01 → out/shot01.mp4（480 秒，記憶體峰值 8.6 GB）",
                 "▶ pic：圖 T2I、2048x2048、0 張參考圖、4,096 列、8 次 DiT、seed 1，估計 80 秒"]
        p = h3jobs.parse_progress(lines)
        self.assertEqual(p["job"], "pic")
        self.assertEqual(p["estimate_s"], 80.0)
        self.assertIsNone(p["step"])
        self.assertEqual(p["finished"], ["shot01"])
        p = h3jobs.parse_progress(lines[:4])
        self.assertEqual((p["job"], p["step"], p["steps"], p["estimate_s"]), ("shot01", 2, 4, 480.0))
        self.assertEqual(p["detail"], "step 2/4 (denoise)  92.1s")
        self.assertEqual(h3jobs.parse_progress(lines[:3])["detail"], "載入中")

    def test_titles(self):
        self.assertEqual(h3jobs.short_title("  A  fox \n runs "), "A fox runs")
        t = h3jobs.short_title("A red fox trots through fresh snow at dawn, soft golden light, slow tracking shot at ground level")
        self.assertEqual(t, "A red fox trots through fresh snow at dawn, soft golden light, slow tracking…")
        self.assertEqual(len(h3jobs.short_title("狐" * 200)), 80)

    def test_safe_names(self):
        self.assertEqual(h3jobs.safe_name("../../etc/passwd"), "passwd")
        self.assertEqual(h3jobs.safe_name("我的 聲音.WAV"), "我的_聲音.wav")
        self.assertEqual(h3jobs.safe_name(".."), "file")
        with self.assertRaises(KeyError):
            h3jobs.Store.job_dir(h3jobs.Store.__new__(h3jobs.Store), "../x")


if __name__ == "__main__":
    unittest.main()
