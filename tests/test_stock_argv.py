# -*- coding: utf-8 -*-
"""The engine command lines of every kind of job that existed before image / tts / drive_audio are frozen: adding job
types must not change one byte of them (tests/stock_argv.json, made from the skill at 7c0cc57). Paths are written
relative to <JOB> (the job folder), <HOME> (H3MAC_HOME) and <FFMPEG>.
Deliberate changes since: text_16x9_preview_fast gained "--w8a8-tile 128/64/4/2" (2026-12-21: same output bits,
M6 fox fast 95.8 -> 92.6 s); then "--w8a8-fc2-split-k 2" (2026-12-21: same output bits; fc2 about -1.5 s per
clip by profile, within the run-to-run spread).

  python3 -m unittest tests/test_stock_argv.py
  H3MAC_GOLDEN_WRITE=1 H3MAC_SKILL_ROOT=<an older checkout> python3 -m unittest tests/test_stock_argv.py   (regenerate)
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("H3MAC_SKILL_ROOT") or HERE.parent).resolve()
GOLDEN = HERE / "stock_argv.json"
os.environ.setdefault("H3MAC_HOME", tempfile.mkdtemp(prefix="h3mac-home-"))
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import h3mac  # noqa: E402

PROMPT = "A lighthouse keeper climbs a spiral staircase at dusk, warm lamp light, slow push-in, waves outside."


def text(**kw):
    return dict({"id": "t", "type": "video", "mode": "text", "prompt": PROMPT, "seconds": 5, "aspect": "16:9",
                 "resolution": "480P", "seed": 7}, **kw)


# (case, job, profile, fast path on)
CASES = [
    ("text_16x9_preview_fast", text(), "preview", True),
    ("text_16x9_preview_stock", text(), "preview", False),
    ("text_9x16_preview", text(aspect="9:16"), "preview", True),
    ("text_16x9_quality", text(), "quality", True),
    ("text_720p_10s_quality", text(resolution="720P", seconds=10), "quality", True),
    ("text_fast_false", text(fast=False), "preview", True),
    ("frames_first", text(mode="frames", first="a.png", aspect="auto"), "preview", True),
    ("frames_first_last", text(mode="frames", first="a.png", last="b.png", aspect="auto"), "quality", True),
    ("ref_pictures_audio", text(mode="ref", aspect="9:16", inputs=["hall.png", "lin.png", "voice.wav"],
                                prompt="@圖片2 walks into the hall from @圖片1 and speaks with the voice of @音訊1."),
     "preview", True),
    ("ref_video", text(mode="ref", aspect="9:16", inputs=["lin.png", "prev.mp4"],
                       prompt="@圖片1 dances like the person in @影片1."), "preview", True),
    ("extend_file", text(mode="ref", aspect="auto", extend="prev.mp4", inputs=["lin.png"],
                         prompt="@圖片1 keeps walking and waves."), "preview", True),
]


class StockArgv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp(prefix="h3mac-argv-"))
        ff = h3mac.ffmpeg_exe()
        cls.ff = ff
        for name, size in (("a.png", "960x540"), ("b.png", "540x960"), ("lin.png", "540x960"), ("hall.png", "960x540")):
            subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:duration=1", "-frames:v", "1",
                            str(cls.dir / name)], check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                        str(cls.dir / "voice.wav")], check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:rate=24:duration=5", "-f", "lavfi",
                        "-i", "sine=duration=5", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        str(cls.dir / "prev.mp4")], check=True)
        cls.saved = (h3mac.ref_ready, h3mac.fast_path_ready)
        h3mac.ref_ready = lambda: True

    @classmethod
    def tearDownClass(cls):
        h3mac.ref_ready, h3mac.fast_path_ready = cls.saved
        shutil.rmtree(cls.dir, ignore_errors=True)

    def argv(self, job, profile, fast):
        h3mac.fast_path_ready = lambda: fast
        plan = h3mac.plan_job(job, profile, rng=random.Random(1), base=self.dir, batch_ids=[job["id"]])
        self.assertNotIn("skip", plan, plan.get("skip"))
        plan["profile_name"] = profile
        cmd = h3mac.engine_cmd(plan, self.dir / ".h3mac" / f"{job['id']}.mp4", self.dir / ".h3mac" / f"{job['id']}.profile.json")
        subs = [(str(self.dir.resolve()), "<JOB>"), (str(self.dir), "<JOB>"), (str(Path(self.ff).resolve()), "<FFMPEG>"),
                (str(self.ff), "<FFMPEG>"), (str(h3mac.HOME.resolve()), "<HOME>"), (str(h3mac.HOME), "<HOME>")]
        out = []
        for c in map(str, cmd):
            for a, b in subs:
                c = c.replace(a, b)
            out.append(c)
        return out

    def test_stock_command_lines_are_unchanged(self):
        got = {name: self.argv(job, profile, fast) for name, job, profile, fast in CASES}
        if os.environ.get("H3MAC_GOLDEN_WRITE"):
            GOLDEN.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            self.skipTest(f"wrote {GOLDEN}")
        want = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(set(got), set(want))
        for name in want:
            with self.subTest(name):
                self.assertEqual(got[name], want[name])


if __name__ == "__main__":
    unittest.main()
