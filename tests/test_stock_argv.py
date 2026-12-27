# -*- coding: utf-8 -*-
"""The engine command lines of every kind of clip are frozen, so a change that was not meant shows up here. Paths are written
relative to <JOB> (the job folder), <HOME> (H3MAC_HOME) and <FFMPEG>.

  stock_argv.json       a skill whose engine is not installed (or older than every switch it asks for)
  stock_argv_full.json  what a user gets: everything setup makes is there, with the pinned engine, on a 24 GB M6 and on a
                        256 GB M5 Ultra. One line per command
  stock_argv_off.json   made before 2026-12-22 and never written again: what H3MAC_FAST_PATH=0 (with H3MAC_REF_TURBO=v0.1 and
                        H3MAC_PROFILE=1) must still give, argument for argument, with everything installed

  python3 -m unittest tests/test_stock_argv.py
  H3MAC_GOLDEN_WRITE=1 python3 -m unittest tests/test_stock_argv.py   (write the first two again: read their diff)
"""
import contextlib
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("H3MAC_SKILL_ROOT") or HERE.parent).resolve()
GOLDEN, FULL = HERE / "stock_argv.json", HERE / "stock_argv_full.json"
os.environ.setdefault("H3MAC_HOME", tempfile.mkdtemp(prefix="h3mac-home-"))
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import h3mac  # noqa: E402
import h3mac_audio  # noqa: E402

PROMPT = "A lighthouse keeper climbs a spiral staircase at dusk, warm lamp light, slow push-in, waves outside."
SPOKEN = "A lighthouse keeper turns to the camera and says, <d>[English] The storm is over.</d>"
LINE = ("subject_definitions:\n<Subject 1> is an adult woman.\n\ndetailed_description:\n"
        "[Shot 1] <Subject 1> (S1) speaks calmly, <d>[English] The storm is over.</d>\n")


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
MORE = [  # only in the full setup
    ("text_spoken", text(prompt=SPOKEN), "preview", True),
    ("text_quick", text(quick=True), "preview", True),
    ("text_10s", text(seconds=10), "preview", True),
    ("text_720p", text(resolution="720P"), "preview", True),
    ("text_12s", text(seconds=12), "preview", True),
    ("frames_first_spoken", text(mode="frames", first="a.png", aspect="auto", prompt=SPOKEN), "preview", True),
    ("frames_first_from_clip", text(mode="frames", first="a.png", aspect="auto", from_clip=True), "preview", True),
    ("frames_first_10s", text(mode="frames", first="a.png", aspect="auto", seconds=10), "preview", True),
    ("drive_picture", text(mode="ref", aspect="9:16", inputs=["lin.png"], drive_audio="voice.wav",
                           prompt="@圖片1 speaks @音訊1 to the camera."), "preview", True),
    ("voice_line", {"id": "t", "type": "tts", "prompt": LINE, "seed": 7}, "preview", True),
]
MACS = {"M6, 24 GB": ("Apple M6", 24), "M5 Ultra, 256 GB": ("Apple M5 Ultra", 256)}
# Every switch h3mac.py asks the engine for before it uses it (h3mac.engine_knows).
ASKED = [h3mac.CARRY_NOISE[-1], h3mac.SOUND_FIRST, h3mac.PICTURE_PROMPT, *h3mac.PICTURE_SWITCHES[::2], '"learned"', *h3mac.LOUDNESS_MAX_GAIN[:1],
         *h3mac.ENCODE_MATMUL, *h3mac.ENCODE_CACHE[:1], *h3mac.MATCH_TONE, *h3mac.EXTEND_SHARPEN[:1], *h3mac.LATER_DIT,
         *(f for flags in (h3mac.LATER_W8A8, h3mac.LATER_DECODE, h3mac.LATER_SOUND, h3mac.LATER_MUX, h3mac.LATER_GPU_POST,
                           *h3mac.LATER_CHIP_DECODER.values()) for f in flags if f.startswith("--"))]


class StockArgv(unittest.TestCase):
    maxDiff = None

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
        if plan.get("extend_src"):  # run_job cuts the end of the source, then builds the command
            plan = dict(plan, tail=str(self.dir / ".h3mac" / "t_tail.mp4")) if self.tail else plan
        out = self.dir / ".h3mac" / (job["id"] + (".wav" if job["type"] == "tts" else ".mp4"))
        cmd = h3mac.engine_cmd(plan, out, self.dir / ".h3mac" / f"{job['id']}.profile.json")
        subs = [(str(self.dir.resolve()), "<JOB>"), (str(self.dir), "<JOB>"), (str(Path(self.ff).resolve()), "<FFMPEG>"),
                (str(self.ff), "<FFMPEG>"), (str(h3mac.HOME.resolve()), "<HOME>"), (str(h3mac.HOME), "<HOME>")]
        out = []
        for c in map(str, cmd):
            for a, b in subs:
                c = c.replace(a, b)
            out.append(c)
        return out
    tail = False

    def compare(self, golden, got):
        if os.environ.get("H3MAC_GOLDEN_WRITE"):
            golden.write_text(json.dumps(got, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            self.skipTest(f"wrote {golden}")
        want = json.loads(golden.read_text(encoding="utf-8"))
        self.assertEqual(set(got), set(want))
        for name in want:
            with self.subTest(name):
                self.assertEqual(got[name], want[name])

    def test_stock_command_lines_are_unchanged(self):
        with mock.patch.multiple(h3mac, chip_name=lambda: "Apple M6", total_memory_gb=lambda: 24):  # the Mac they were written on
            self.compare(GOLDEN, {name: self.argv(job, profile, fast) for name, job, profile, fast in CASES})

    @contextlib.contextmanager
    def everything_installed(self, chip, memory):
        """What setup makes counts as there, with an engine that has every switch h3mac.py asks for."""
        cli = h3mac.ENGINE / "minimax_h3_mlx" / "generate_cli.py"
        self.assertFalse(cli.exists())
        cli.parent.mkdir(parents=True, exist_ok=True)
        cli.write_text(" ".join(ASKED), encoding="utf-8")
        self.tail = True
        try:
            with mock.patch.multiple(h3mac, chip_name=lambda: chip, total_memory_gb=lambda: memory, int8_ready=h3mac.fast_parts_on,
                                     adapter_ready=lambda *a, **k: True, tts_q4_ready=lambda: True, tw2s_batch=lambda texts: texts), \
                    mock.patch.object(h3mac_audio, "ref_w8a8_ready", lambda h: True):
                yield
        finally:
            self.tail = False
            cli.unlink()

    def test_what_a_user_gets_is_unchanged(self):
        got = {}
        for mac, (chip, memory) in MACS.items():
            with self.everything_installed(chip, memory):
                for name, job, profile, fast in CASES + MORE:
                    if fast:
                        got[f"{mac}: {name}"] = shlex.join(self.argv(job, profile, fast))
        self.compare(FULL, got)

    def test_the_pinned_engine_has_every_switch(self):
        """A switch the engine does not know is left out without a word (engine_knows), and the user gets the slower or the
        older clip; one that is not asked for stops the engine. So: each one is in the pinned engine's command line."""
        series = "".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(h3mac.PATCHES.glob("*.patch")))
        added = set(re.findall(r'^\+.*?"(--[a-z0-9-]+)"', series, re.M))
        used = {a for line in json.loads(FULL.read_text(encoding="utf-8")).values() for a in shlex.split(line)
                if re.fullmatch(r"--[a-z0-9-]+", a)}
        self.assertGreater(len(used), 80)
        self.assertEqual(sorted((used | {f for f in ASKED if f.startswith("--")}) - added), [])
        self.assertIn('"learned"', series)

    def test_the_switch_off_gives_the_command_lines_from_before(self):
        want = json.loads((HERE / "stock_argv_off.json").read_text(encoding="utf-8"))
        cli = h3mac.ENGINE / "minimax_h3_mlx" / "generate_cli.py"
        store = h3mac.MODELS / h3mac.FAST_W8A8
        parts = [h3mac.MODELS / h3mac.FAST_LORA, *(store / f for f in h3mac.fast_w8a8_missing()), cli]
        made = [p for p in parts if not p.exists()]
        try:
            for p in made:  # the adapter, the W8A8 store and an engine that has every switch
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(" ".join(ASKED), encoding="utf-8")
            for off in (True, False):
                with mock.patch.dict(os.environ, H3MAC_FAST_PATH="0" if off else "1", H3MAC_REF_TURBO="v0.1", H3MAC_PROFILE="1"), \
                        mock.patch.object(h3mac, "adapter_ready", lambda *a, **k: True):
                    ready = type(self).saved[1]()
                    self.assertEqual(ready, not off)
                    for name, job, profile, _ in CASES:
                        if name in want:
                            with self.subTest(name, off=off):
                                # the switch, not a missing file, is what brings the old command back
                                self.assertEqual(self.argv(job, profile, ready) == want[name], off)
        finally:
            for p in made:
                p.unlink()


if __name__ == "__main__":
    unittest.main()
