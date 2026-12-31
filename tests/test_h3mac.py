# -*- coding: utf-8 -*-
"""h3mac.py without a GPU: manifest handling, skip reasons, engine command lines, results.json, media checks.

  python3 -m unittest discover -s tests          (or: uv run --no-project --python 3.12 python -m unittest ...)
"""
import array
import contextlib
import hashlib
import io
import itertools
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import unittest.mock
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_HOME = tempfile.mkdtemp(prefix="h3mac-home-")
os.environ.pop("H3MAC_PROFILE", None)
os.environ["H3MAC_HOME"] = TMP_HOME  # before the import: run() takes its lock there, never in the real ~/h3
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import h3mac  # noqa: E402
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "remote"))
import remote_job  # noqa: E402

PROMPT = "A lighthouse keeper climbs a spiral staircase at dusk, warm lamp light, slow push-in, waves outside."


def setUpModule():
    """Times and command lines in these tests are those of an M6 with 24 GB, whatever Mac runs them; a test about another
    one says so."""
    mac = mock.patch.multiple(h3mac, chip_name=lambda: "Apple M6", total_memory_gb=lambda: 24)
    mac.start()
    unittest.addModuleCleanup(mac.stop)


def text_job(**kw):
    return dict({"id": "shot01", "type": "video", "mode": "text", "prompt": PROMPT, "seconds": 5,
                 "aspect": "16:9", "resolution": "480P", "seed": 7}, **kw)


def without(cmd, *flags):
    """The command without these flags and their values."""
    out = list(cmd)
    for flag in flags:
        while flag in out:
            del out[out.index(flag):out.index(flag) + 2]
    return out


def write_adapter(folder):
    """A converted LoRA of two small files, with the parts of its manifest that the skill reads."""
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "shards").mkdir(parents=True)
    shards = []
    for i in range(2):
        data = str(i).encode() * 10
        (folder / "shards" / str(i)).write_bytes(data)
        shards.append({"file": f"shards/{i}", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    (folder / "adapter.safetensors.index.json").write_text(json.dumps({"weight_map": {f"w{i}": f"shards/{i}" for i in range(2)}}))
    (folder / "conversion_manifest.json").write_text(json.dumps({"output": {
        "streaming_index": "adapter.safetensors.index.json", "streaming_shards": shards}}))


class Plan(unittest.TestCase):
    def test_text_job_runs_with_the_same_canvas_as_colab(self):
        p = h3mac.plan_job(text_job(aspect="9:16"), "preview")
        self.assertNotIn("skip", p)
        self.assertEqual((p["width"], p["height"]), (480, 864))  # h3graph.dims: 480P 9:16
        self.assertEqual(p["frames"], 124)                       # 5 s -> 17n+5
        self.assertEqual(p["seed"], 7)
        self.assertEqual(p["steps"], h3mac.PROFILES["preview"]["steps"])
        self.assertEqual(p["warnings"], [])

    def test_default_resolution_comes_from_the_profile(self):
        job = text_job()
        del job["resolution"]
        p = h3mac.plan_job(job, "quality")
        self.assertEqual((p["width"], p["height"]), h3mac.G.dims("16:9", h3mac.PROFILES["quality"]["resolution"]))
        self.assertEqual(p["steps"], h3mac.PROFILES["quality"]["steps"])

    def test_every_unsupported_mode_is_skipped_with_a_reason(self):
        cases = {
            "ref": text_job(mode="ref"),
            "default mode is ref": {k: v for k, v in text_job().items() if k != "mode"},
            "image": {"id": "img", "type": "image", "prompt": "x"},
            "tts": {"id": "line", "type": "tts", "prompt": "x"},
            "drive_audio": text_job(drive_audio="inputs/song.wav"),
            "1080P": text_job(resolution="1080P"),
        }
        for name, job in cases.items():
            with self.subTest(name):
                p = h3mac.plan_job(job, "preview")
                self.assertIn("skip", p)
                self.assertGreater(len(p["skip"]), 20)
        # without the Ref2VA / P-Image weights a ref / tts / drive / image job says how to get them; text / frames are not affected
        for name in ("ref", "tts", "drive_audio", "image"):
            self.assertIn("setup", h3mac.plan_job(cases[name], "preview")["skip"])

    def test_what_the_engine_cannot_honour_is_a_warning_not_silence(self):
        p = h3mac.plan_job(text_job(intensity="high", model_set="official", seconds=2), "preview")
        w = " ".join(p["warnings"])
        self.assertIn("intensity=high", w)
        self.assertIn("model_set=official", w)
        self.assertIn("短於 5 秒", w)
        self.assertIn("實際長度 2.33 秒", w)  # 48 frames -> 56

    def test_sizes_beyond_the_verified_envelope_are_flagged(self):
        self.assertEqual(h3mac.plan_job(text_job(), "preview")["warnings"], [])
        for job in (text_job(seconds=10), text_job(resolution="720P")):
            self.assertTrue(any("只量過" in w for w in h3mac.plan_job(job, "preview")["warnings"]), job)

    def test_fast_false_takes_quality_steps(self):
        p = h3mac.plan_job(text_job(fast=False), "preview")
        self.assertEqual(p["steps"], h3mac.PROFILES["quality"]["steps"])
        self.assertTrue(any("fast: false" in w for w in p["warnings"]))

    def test_seed_is_drawn_when_absent_and_kept(self):
        job = text_job()
        del job["seed"]
        p = h3mac.plan_job(job, "preview", rng=random.Random(1))
        self.assertIsInstance(p["seed"], int)
        self.assertEqual(p["seed"], random.Random(1).randint(0, 2**48))

    def test_frame_and_token_math(self):
        self.assertEqual([h3mac.frames_for(s) for s in (1, 5, 10, 15)], [39, 124, 243, 362])
        self.assertEqual(h3mac.tokens_for(768, 448, 5), 37 * 14 * 24)


@unittest.skipUnless(h3mac.ffmpeg_exe(), "no ffmpeg on this machine")
class Reference(unittest.TestCase):
    """mode ref (Ref2VA) and extend, with the weights check stubbed (no 70 GB on a test machine)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-ref-"))
        ff = h3mac.ffmpeg_exe()
        for name, size in (("lin.png", "540x960"), ("hall.png", "960x540")):
            subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:duration=1",
                            "-frames:v", "1", str(self.dir / name)], check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", str(self.dir / "voice.wav")],
                       check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:rate=24:duration=5", "-f", "lavfi",
                        "-i", "sine=duration=5", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        str(self.dir / "prev.mp4")], check=True)
        self._ready = h3mac.ref_ready
        h3mac.ref_ready = lambda: True

    def tearDown(self):
        h3mac.ref_ready = self._ready
        shutil.rmtree(self.dir, ignore_errors=True)

    def ref_job(self, **kw):
        return dict({"id": "shot01", "type": "video", "mode": "ref", "seconds": 5, "aspect": "9:16",
                     "resolution": "480P", "seed": 3, "inputs": ["hall.png", "lin.png", "voice.wav"],
                     "prompt": "@圖片2 walks into the hall from @圖片1 and speaks with the voice of @音訊1."}, **kw)

    def test_pictures_and_audio_go_to_the_ref2va_engine_in_mention_order(self):
        p = h3mac.plan_job(self.ref_job(), "preview", base=self.dir)
        self.assertNotIn("skip", p)
        self.assertEqual(p["task"], "Ref2VA")
        self.assertEqual((p["width"], p["height"]), (480, 864))
        self.assertIn("<Picture 1> walks into the hall from <Picture 2>", p["prompt"])
        self.assertIn("<Audio 1>", p["prompt"])
        self.assertEqual([h3mac.image_size(x) for x in p["ref_images"]], [(540, 960), (960, 540)])  # lin, then hall
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        self.assertEqual(cmd[cmd.index("--transformer") + 1], str(h3mac.REF_TRANSFORMER))
        self.assertEqual(cmd[cmd.index("--turbo-lora") + 1], str(h3mac.REF_TURBO))
        self.assertEqual(cmd[cmd.index("--ref-image-size") + 1], "match")
        self.assertEqual([cmd[i + 1] for i, c in enumerate(cmd) if c == "--ref-image"],
                         [str(Path(x).resolve()) for x in p["ref_images"]])
        self.assertEqual(cmd[cmd.index("--ref-audio") + 1], str((self.dir / "voice.wav").resolve()))
        self.assertIn("--vision-encoder", cmd)
        self.assertNotIn("--image", cmd)
        self.assertGreater(p["estimate_s"], h3mac.plan_job(text_job(aspect="9:16"), "preview")["estimate_s"])

    def test_what_ref2va_cannot_take_is_a_skip_with_the_reason(self):
        cases = {"no mention": "A man walks into a hall.", "audio only": "Someone speaks like @音訊1."}
        for name, prompt in cases.items():
            with self.subTest(name):
                p = h3mac.plan_job(self.ref_job(prompt=prompt), "preview", base=self.dir)
                self.assertIn("圖片", p["skip"])
        self.assertIn("找不到", h3mac.plan_job(self.ref_job(inputs=["nope.png"]), "preview", base=self.dir)["skip"])

    def test_a_phone_clip_stored_landscape_with_a_rotation_is_portrait(self):
        ff = h3mac.ffmpeg_exe()
        coded, phone = self.dir / "coded.mp4", self.dir / "phone.mp4"
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=864x480:rate=24:duration=5", "-f", "lavfi",
                        "-i", "sine=duration=5", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        str(coded)], check=True)
        subprocess.run([ff, "-v", "error", "-display_rotation", "90", "-i", str(coded), "-c", "copy", str(phone)],
                       check=True)
        self.assertEqual(h3mac.probe(phone)[0], (480, 864))
        self.assertEqual(h3mac.probe(coded)[0], (864, 480))
        p = h3mac.plan_job(self.ref_job(inputs=["lin.png"], extend="phone.mp4", aspect="auto",
                                        prompt="@圖片1 keeps walking."), "preview", base=self.dir)
        self.assertEqual((p["width"], p["height"]), (480, 864))  # the extension follows the upright source
        tail = self.dir / "tail.mp4"
        h3mac.conform(phone, tail, 480, 864, True, tail=3.0)
        self.assertEqual(h3mac.probe(tail)[0], (480, 864))

    def test_a_reference_video_goes_after_the_pictures_and_its_sound_is_numbered_before_the_audio_clips(self):
        p = h3mac.plan_job(self.ref_job(inputs=["prev.mp4", "lin.png", "voice.wav"],
                                        prompt="@圖片1 dances like @影片1 and sings with the voice of @音訊1."),
                           "preview", base=self.dir)
        self.assertNotIn("skip", p)
        # prev.mp4 has sound: it is <Audio 1> to H3 (before <Video 1>), so the audio clip is <Audio 2>
        self.assertIn("<Picture 1> dances like <Video 1> and sings with the voice of <Audio 2>.", p["prompt"])
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        self.assertEqual(cmd[cmd.index("--ref-video") + 1], str((self.dir / "prev.mp4").resolve()))
        self.assertEqual(cmd[cmd.index("--ref-video-size") + 1], "match")
        self.assertEqual(cmd[cmd.index("--ref-audio") + 1], str((self.dir / "voice.wav").resolve()))
        alone = h3mac.plan_job(self.ref_job(inputs=["lin.png"], prompt="@圖片1 dances."), "preview", base=self.dir)
        # a 5 s 480x864 reference video next to a 480x864 clip: about as many rows again, about twice the time
        self.assertGreater(p["estimate_s"], 1.7 * alone["estimate_s"] - h3mac.REF_FIXED_S)
        self.assertGreater(h3mac.ref_video_rows(480, 864, 5.0, True, 480, 864, 5), 15000)
        self.assertEqual(h3mac.ref_video_rows(480, 864, 0.1, True, 480, 864, 5), 0)
        # about 29 min measured for this pair (5 s reference video next to a 480x864 5 s clip): the estimate is close
        self.assertTrue(24 * 60 < p["estimate_s"] < 34 * 60, p["estimate_s"])
        # two such videos would not fit this machine: skipped with the numbers
        shutil.copy(self.dir / "prev.mp4", self.dir / "prev2.mp4")
        two = h3mac.plan_job(self.ref_job(inputs=["prev.mp4", "prev2.mp4", "lin.png"],
                                          prompt="@圖片1 dances like @影片1 and @影片2."), "preview", base=self.dir)
        self.assertIn("列", two["skip"])
        self.assertIn("分鐘", two["skip"])
        # a prompt that names the video's own sound as <Audio 1> (no audio file in inputs): a reason that says how
        named = h3mac.plan_job(self.ref_job(inputs=["lin.png", "prev.mp4"],
                                            prompt="<Picture 1> dances like <Video 1> in the voice of <Audio 1>."),
                               "preview", base=self.dir)
        self.assertIn("不用點名", named["skip"])
        # a video alone is enough
        p = h3mac.plan_job(self.ref_job(inputs=["prev.mp4"], prompt="A dancer moves like @影片1."), "preview",
                           base=self.dir)
        self.assertNotIn("skip", p)
        self.assertEqual(p["ref_images"], [])

    def test_extend_pins_the_source_tail_and_adds_its_last_frame_as_the_last_picture(self):
        # a prompt written with H3's labels (the web page's rewriter), naming the last frame itself
        prompt = ("<Picture 1> keeps walking.\n<Picture 2> is the last frame of the previous clip; "
                  "the video continues directly from it.")
        p = h3mac.plan_job(self.ref_job(inputs=["lin.png"], extend="prev.mp4", prompt=prompt, aspect="auto"),
                           "preview", base=self.dir)
        self.assertNotIn("skip", p)
        self.assertEqual((p["width"], p["height"]), (480, 864))  # follows the source
        self.assertEqual(len(p["ref_images"]), 2)
        self.assertEqual(h3mac.image_size(p["ref_images"][1]), (480, 864))  # the source's last frame
        self.assertEqual(p["prompt"].count("is the last frame of the previous clip"), 1)
        self.assertIn("<Picture 2> is the last frame", p["prompt"])
        self.assertEqual(p["extend_src"]["path"], str(self.dir / "prev.mp4"))
        p["tail"] = str(self.dir / "tail.mp4")
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        self.assertEqual(cmd[cmd.index("--context-frames") + 1], "22")
        self.assertEqual(cmd[cmd.index("--context-audio-frames") + 1], "24")
        self.assertTrue(any("切掉" in w for w in p["warnings"]))

    def test_extend_of_an_earlier_job_is_planned_when_it_runs(self):
        p = h3mac.plan_job(self.ref_job(inputs=["lin.png"], extend="shot00", prompt="@圖片1 keeps walking."),
                           "preview", base=self.dir, batch_ids=["shot00", "shot01"])
        self.assertTrue(p.get("deferred"))
        out = self.dir / "out"
        out.mkdir()
        shutil.copy(self.dir / "prev.mp4", out / "shot00.mp4")
        p = h3mac.plan_job(self.ref_job(inputs=["lin.png"], extend="shot00", prompt="@圖片1 keeps walking."),
                           "preview", base=self.dir, batch_ids=["shot00", "shot01"])
        self.assertNotIn("deferred", p)
        self.assertEqual(p["extend_src"]["path"], str(out / "shot00.mp4"))

    def extend_run(self, extend, name, knows=True, canvas=(480, 864), extend_from="latent"):
        """One extend job with a stand-in engine that writes its clip and its tail; returns (its arguments, the result)."""
        engine = self.dir / "engine" / "minimax_h3_mlx" / "generate_cli.py"
        engine.parent.mkdir(parents=True, exist_ok=True)
        engine.write_text('parser.add_argument("--hold-tail")' if knows else "", encoding="utf-8")
        head = json.dumps({"__metadata__": {"format": "h3-clip-tail-1"}, "video": {"dtype": "F32", "data_offsets": [4, 8],
                           "shape": [1, 24, 7, canvas[1] // 16, canvas[0] // 16]}, "audio": {"dtype": "F32",
                           "data_offsets": [0, 4], "shape": [2, 32, 37]}}).encode()
        (self.dir / "new.tail").write_bytes(len(head).to_bytes(8, "little") + head + b"\0" * 8)
        fake = self.dir / "fake.py"
        fake.write_text("import json, shutil, sys\na = sys.argv\njson.dump(a, open(a[1], 'w'))\n"
                        "shutil.copy(a[2], a[a.index('--output') + 1])\n"
                        "if '--save-tail' in a: shutil.copy(a[3], a[a.index('--save-tail') + 1])\n", encoding="utf-8")
        job = self.ref_job(id=name, inputs=["lin.png"], prompt="@圖片1 keeps walking.", **({"extend": extend} if extend else {}),
                           **({"extend_from": extend_from} if extend and extend_from else {}))
        work, out, seen = self.dir / ".h3mac", self.dir / "out", self.dir / "argv.json"
        out.mkdir(exist_ok=True)
        real, old = h3mac.engine_cmd, h3mac.ENGINE
        h3mac.ENGINE = self.dir / "engine"
        plan = h3mac.plan_job(job, "preview", base=self.dir, batch_ids=["shot00", "shot01", name])
        plan["profile_name"] = "preview"
        h3mac.engine_cmd = lambda *a: [sys.executable, "-I", str(fake), str(seen), str(self.dir / "prev.mp4"),
                                       str(self.dir / "new.tail")] + real(*a)[2:]
        try:
            with unittest.mock.patch.object(h3mac, "join_jumps", lambda *a: False):   # the stand-in goes on with any picture
                res = h3mac.run_job(job, plan, work, out, 0.0)
        finally:
            h3mac.engine_cmd, h3mac.ENGINE = real, old
        self.assertEqual(res["status"], "done", res)
        return json.loads(seen.read_text(encoding="utf-8")), res

    def test_an_extension_continues_from_the_latent_of_a_clip_made_here(self):
        argv, res = self.extend_run(None, "shot00")
        self.assertIn("--save-tail", argv)
        self.assertNotIn("continued_from", res)
        first = self.dir / "out" / "shot00.mp4"
        tails = self.dir / ".h3mac" / "tails"
        kept = tails / f"{h3mac.sha256_file(first)}.safetensors"
        self.assertEqual([t.name for t in tails.iterdir()], [kept.name])
        for name, source in (("shot01", "shot00"), ("shot02", "shot01")):  # and a chain: from the joined clip's own end
            argv, res = self.extend_run(source, name)
            made = self.dir / "out" / f"{source}.mp4"
            self.assertEqual(argv[argv.index("--hold-tail") + 1],
                             str((tails / f"{h3mac.sha256_file(made)}.safetensors").resolve()))
            self.assertNotIn("--context-video", argv)
            self.assertEqual(res["continued_from"], "latent")
            self.assertIn("--sdpa-out-concat", argv)
            for made in (f"{name}.mp4", f"{name}_part.mp4"):
                self.assertTrue((tails / f"{h3mac.sha256_file(self.dir / 'out' / made)}.safetensors").is_file(), made)
        self.assertEqual(list((self.dir / ".h3mac").glob("*.tail.safetensors")), [])

    def test_without_a_fitting_latent_the_frames_are_pinned_as_before(self):
        self.extend_run(None, "shot00")
        edited = self.dir / "edited.mp4"
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-i", str(self.dir / "out/shot00.mp4"), "-c", "copy", "-t", "4",
                        str(edited)], check=True)
        def pinned(argv, res):
            self.assertIn("--context-video", argv)
            self.assertNotIn("--hold-tail", argv)
            self.assertEqual(res["continued_from"], "pixels")
            self.assertIn("--sdpa-out-concat", argv)   # the same-output switches, like every Ref2VA clip
        pinned(*self.extend_run("edited.mp4", "shot01"))
        pinned(*self.extend_run("shot00", "shot01", extend_from=None))     # the default
        with unittest.mock.patch.dict(os.environ, {"H3MAC_EXTEND": "latent"}):
            pinned(*self.extend_run("shot00", "shot01", extend_from="pixels"))   # what the job says comes first
            self.assertEqual(self.extend_run("shot00", "shot01", extend_from=None)[1]["continued_from"], "latent")
        wrong = h3mac.plan_job(self.ref_job(extend="out/shot00.mp4", extend_from="latnet"), "preview", base=self.dir)
        self.assertIn("extend_from", wrong["skip"])
        argv, res = self.extend_run("shot00", "shot01", knows=False)  # an engine from before the switch
        pinned(argv, res)
        self.assertNotIn("--save-tail", argv)
        self.extend_run(None, "shot00", canvas=(864, 480))
        pinned(*self.extend_run("shot00", "shot01"))  # another size
        tail = self.dir / ".h3mac" / "tails" / f"{h3mac.sha256_file(self.dir / 'out/shot00.mp4')}.safetensors"
        whole = tail.read_bytes()
        self.assertIsNotNone(h3mac.tail_canvas(tail))
        deep = b"[" * 60000
        for damaged in (b"", b"\x05\0\0\0\0\0\0\0[1,2]", b"\xff" * 40, whole[:-1], whole + b"x",
                        whole[:-4] + b"\xff" * 4,   # a value that is no number: the engine would refuse it
                        whole.replace(b"h3-clip-tail-1", b"h3-clip-tail-2"), len(deep).to_bytes(8, "little") + deep):
            tail.write_bytes(damaged)
            self.assertIsNone(h3mac.tail_canvas(tail), damaged[:40])

    def test_a_tail_that_cannot_be_kept_costs_no_clip(self):
        (self.dir / ".h3mac").mkdir(exist_ok=True)
        (self.dir / ".h3mac" / "tails").write_text("a file where the folder should be", encoding="utf-8")
        _, res = self.extend_run(None, "shot00")   # extend_run asserts that it is done
        self.assertIn("結尾資料沒有存好", res["warning"])
        self.assertTrue((self.dir / "out" / "shot00.mp4").is_file())

    def test_a_full_disk_leaves_no_part_of_a_tail(self):
        def full(src, dst):
            Path(dst).write_bytes(b"part")
            raise OSError(28, "No space left on device")
        with unittest.mock.patch.object(h3mac.shutil, "copy", full):
            tail, clip = self.dir / "a.tail.safetensors", self.dir / "a.mp4"
            clip.write_bytes(b"clip")
            tail.write_bytes(b"a tail")
            with unittest.mock.patch.object(h3mac, "tail_canvas", lambda p: (480, 864)):
                self.assertIn("No space left", h3mac.keep_tail(tail, self.dir / ".h3mac", [clip]))
        self.assertEqual(list((self.dir / ".h3mac" / "tails").iterdir()), [])
        self.assertFalse(tail.exists())
        tail.write_bytes(b"\x40\0\0\0\0\0\0\0{")   # the engine could only write half of it
        self.assertIn("檔案不完整", h3mac.keep_tail(tail, self.dir / ".h3mac", [clip]))
        self.assertEqual(list((self.dir / ".h3mac" / "tails").iterdir()), [])

    def test_a_latent_that_was_asked_for_and_is_not_there_is_said(self):
        self.extend_run(None, "shot00", canvas=(864, 480))
        said = {}
        with unittest.mock.patch.object(h3mac, "engine_holds_tails", lambda: True):
            for want in ("latent", "pixels", None):
                job = self.ref_job(inputs=["lin.png"], extend="out/shot00.mp4", prompt="@圖片1 walks on.", **({"extend_from": want} if want else {}))
                said[want] = [w for w in h3mac.plan_job(job, "preview", base=self.dir)["warnings"] if "extend_from" in w]
        self.assertEqual({k: len(v) for k, v in said.items()}, {"latent": 1, "pixels": 0, None: 0})

    def test_a_clip_that_was_remade_after_planning_is_planned_again(self):
        self.extend_run(None, "shot00")
        made, engine = self.dir / "out" / "shot00.mp4", h3mac.ENGINE
        h3mac.ENGINE = self.dir / "engine"
        try:
            plan = h3mac.plan_job(self.ref_job(inputs=["lin.png"], extend="out/shot00.mp4", extend_from="latent",
                                               prompt="@圖片1 keeps walking."), "preview", base=self.dir)
            self.assertTrue(plan["hold_tail"])
            self.assertFalse(h3mac.tail_changed(plan, self.dir / ".h3mac"))
            subprocess.run([h3mac.ffmpeg_exe(), "-y", "-v", "error", "-i", str(self.dir / "prev.mp4"), "-t", "3", str(made)],
                           check=True)
            self.assertTrue(h3mac.tail_changed(plan, self.dir / ".h3mac"))
            self.assertFalse(h3mac.tail_changed({"skip": "x"}, self.dir / ".h3mac"))
        finally:
            h3mac.ENGINE = engine

    def test_a_clip_that_jumps_at_the_join_is_filmed_once_more_from_the_last_frames(self):
        ff = h3mac.ffmpeg_exe()
        self.extend_run(None, "shot00")
        other = self.dir / "other.mp4"
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "color=white:size=480x864:rate=24:duration=2", "-f", "lavfi", "-i",
                        "sine=frequency=440:sample_rate=32000:duration=2", "-c:v", "libx264", "-c:a", "aac", str(other)], check=True)
        source, still = self.dir / "out" / "shot00.mp4", self.dir / "still.mp4"
        self.assertTrue(h3mac.join_jumps(source, other))
        self.assertFalse(h3mac.join_jumps(other, other))              # a shot that stands still, goes on standing still
        self.assertIsNone(h3mac.join_jumps(source, self.dir / "lin.png"))
        subprocess.run([ff, "-v", "error", "-i", str(source), "-vf", "reverse", "-an", str(still)], check=True)
        self.assertFalse(h3mac.join_jumps(source, still))             # goes on from the very same frame
        for frames, jumps in ((7, True), (20, False)):                # another picture 7 frames later; a cut of its own much later
            cut = self.dir / f"cut{frames}.mp4"
            subprocess.run([ff, "-v", "error", "-i", str(still), "-i", str(other), "-filter_complex",
                            f"[0:v]trim=end_frame={frames},setpts=PTS-STARTPTS[a];[1:v]trim=end_frame=30,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1[v]",
                            "-map", "[v]", str(cut)], check=True)
            self.assertEqual(h3mac.join_jumps(source, cut), jumps)
        tail = f"[0:v]trim=end_frame=30,setpts=PTS-STARTPTS"
        for name, picture, jumps in (("flash", f"{tail},drawbox=color=white:t=fill:enable='eq(n,5)'[v]", False),   # one white frame
                                     ("light", f"{tail},eq=brightness='min(0.4,n*0.02)':eval=frame[v]", False)):         # slowly brighter
            clip = self.dir / f"{name}.mp4"
            subprocess.run([ff, "-v", "error", "-i", str(still), "-filter_complex", picture, "-map", "[v]", str(clip)], check=True)
            self.assertEqual(h3mac.join_jumps(source, clip), jumps, name)
        dark = []
        for k, clip in enumerate((source, self.dir / "cut7.mp4")):     # the same cut at a third of the light
            dark.append(self.dir / f"dark{k}.mp4")
            subprocess.run([ff, "-v", "error", "-i", str(clip), "-vf", "lutyuv=y=16+(val-16)/3", "-an", str(dark[-1])], check=True)
        self.assertTrue(h3mac.join_jumps(*dark))
        (self.dir / "engine" / "scripts").mkdir()
        (self.dir / "engine" / "scripts" / "generate.py").write_text(
            f"import json, os, shutil, sys\na = sys.argv\nopen({str(self.dir / 'runs.jsonl')!r}, 'a').write(json.dumps(a) + '\\n')\n"
            f"if '--context-video' in a and os.path.exists({str(self.dir / 'broken')!r}): sys.exit(3)\n"
            f"shutil.copy({str(other)!r} if '--hold-tail' in a else {str(self.dir / 'prev.mp4')!r}, a[a.index('--output') + 1])\n"
            f"shutil.copy({str(self.dir / 'new.tail')!r}, a[a.index('--save-tail') + 1])\n", encoding="utf-8")
        jobs = [self.ref_job(id=name, inputs=["lin.png"], extend=src, extend_from="latent", prompt="@圖片1 keeps walking.")
                for name, src in (("shot01", "out/shot00.mp4"), ("shot02", "shot01"))]
        (self.dir / "manifest.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")

        def batch(plan_job=h3mac.plan_job):
            (self.dir / "runs.jsonl").unlink(missing_ok=True)
            with unittest.mock.patch.object(h3mac, "ENGINE", self.dir / "engine"), unittest.mock.patch.object(h3mac, "check", lambda *a, **k: True), \
                    unittest.mock.patch.object(h3mac, "PY", Path(sys.executable)), unittest.mock.patch.object(h3mac, "plan_job", plan_job):
                h3mac.run(type("A", (), {"manifest": str(self.dir / "manifest.json"), "force": True, "confirmed": True, "profile": "preview"})())
            runs = [json.loads(line) for line in (self.dir / "runs.jsonl").read_text().splitlines()]
            res = json.loads((self.dir / "out" / "results.json").read_text(encoding="utf-8"))
            self.assertEqual([res[n]["status"] for n in ("shot01", "shot02")], ["done"] * 2)
            self.assertTrue(res["shot01"]["join_jumped"])
            return res, ["latent" if "--hold-tail" in r else "pixels" for r in runs]
        res, runs = batch()
        self.assertEqual(runs, ["latent", "pixels"] * 2)
        self.assertEqual([res[n]["continued_from"] for n in ("shot01", "shot02")], ["pixels"] * 2)
        (self.dir / "broken").touch()                                 # the second take fails: the first one is delivered
        res, runs = batch()
        self.assertEqual(runs, ["latent", "pixels", "latent"])        # shot02 goes on from the white picture, no jump
        self.assertEqual([res[n]["continued_from"] for n in ("shot01", "shot02")], ["latent"] * 2)
        self.assertIn("沒有重拍成功", res["shot01"]["warning"])
        self.assertNotIn("join_jumped", res["shot02"])
        def full(*a, **k):
            raise subprocess.CalledProcessError(1, "ffmpeg")
        with unittest.mock.patch.object(h3mac, "conform", full):      # or the source's last frames cannot be cut
            res, runs = batch()
        self.assertEqual(runs, ["latent"] * 2)
        self.assertIn("沒有重拍成功", res["shot01"]["warning"])
        real = h3mac.plan_job                                         # or it does not fit: more rows than the first
        res, runs = batch(lambda j, *a, **k: {"skip": "too big"} if j["id"] in h3mac.RUN_STATE["pixels"] else real(j, *a, **k))
        self.assertEqual(runs, ["latent"] * 2)
        self.assertIn("沒有重拍成功", res["shot01"]["warning"])
        self.assertEqual(h3mac.RUN_STATE["pixels"], set())
        self.assertEqual(list((self.dir / ".h3mac").glob("*.tail.safetensors")), [])

    def grey_clip(self, name, frames, first, sound, rate=24, size="64x64"):
        """Frame n is grey level 40 + first + n (per 1/24 s); the sound is a tone of `sound` seconds, None: no track."""
        ff, out = h3mac.ffmpeg_exe(), self.dir / name
        track = [] if sound is None else ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=32000:duration={sound:.6f}"]
        subprocess.run([ff, "-y", "-v", "error", "-f", "lavfi", "-i",
                        f"color=black:size={size}:rate={rate}:duration={frames / rate:.6f},format=yuv420p,"
                        f"geq=lum='{40 + first}+floor(N*24/{rate})':cb=128:cr=128", *track,
                        "-c:v", "libx264", "-qp", "0", "-c:a", "aac", str(out)], check=True)
        return out

    def greys(self, path):
        return subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-i", str(path), "-vf", "scale=1:1,format=gray", "-f",
                               "rawvideo", "-"], capture_output=True, check=True).stdout

    def shown_at(self, path):
        """When each frame is shown, in seconds, off the packets."""
        out = subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "framecrc",
                              "-"], capture_output=True, text=True, check=True).stdout
        base = next(line.split()[-1] for line in out.splitlines() if line.startswith("#tb 0")).split("/")
        return sorted(int(line.split(",")[2]) * int(base[0]) / int(base[1]) for line in out.splitlines() if line[0] != "#")

    def test_joining_a_continued_clip_loses_and_repeats_no_frame_and_keeps_the_sound_in_place(self):
        # the sound a little shorter or longer than the picture (the engine's own clips), much longer, much shorter, none
        cases = ((124, 124 / 24 - 0.012), (124, 124 / 24 + 0.0083), (56, 56 / 24 - 0.04), (96, 96 / 24 + 0.9), (96, 1.0),
                 (60, None))
        for mac, (frames, sound) in itertools.product((h3mac, remote_job), cases):     # this Mac and the Colab job
            with self.subTest(mode=mac.__name__, frames=frames, sound=sound):
                first, out = self.grey_clip("a.mp4", frames, 0, sound), self.dir / "ab.mp4"
                second = self.grey_clip("b.mp4", 34, frames, 34 / 24 + 0.0083)
                mac.join_clips(first, second, out, 64, 64, sound is not None)
                grey = self.greys(out)
                self.assertEqual(len(grey), frames + 34)
                steps = [b - a for a, b in zip(grey, grey[1:])]
                self.assertTrue(all(1 <= d <= 2 for d in steps), steps)   # video levels: 255 / 219 per frame, none twice
                self.assertAlmostEqual(grey[-1] - grey[0], (frames + 33) * 255 / 219, delta=1.5)
                at = self.shown_at(out)                                   # no frame stands still at the join
                self.assertLess(max(b - a for a, b in zip(at, at[1:])), 1.5 / 24)
                self.assertEqual(len(at), frames + 34)
                pcm = subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-i", str(out), "-f", "s16le", "-ac", "1", "-ar",
                                      "48000", "-"], capture_output=True, check=True).stdout
                self.assertAlmostEqual(len(pcm) / 2 / 48000, (frames + 34) / 24, delta=0.03)

    def test_a_source_from_elsewhere_is_joined_at_the_clips_size_and_rate(self):
        first = self.grey_clip("phone30.mp4", 90, 0, 3.2, rate=30, size="200x120")   # 3 s: 72 frames at 24 fps
        second, out = self.grey_clip("b.mp4", 34, 72, 34 / 24), self.dir / "ab.mp4"
        self.assertEqual(h3mac.frames_at_24(first), 72)
        h3mac.join_clips(first, second, out, 64, 64)
        self.assertEqual(h3mac.probe(out)[0], (64, 64))
        self.assertEqual(h3mac.frames_at_24(out), 72 + 34)
        self.assertGreaterEqual(self.greys(out)[72] - self.greys(out)[71], 1)

    def test_a_picture_that_starts_after_its_sound_stays_in_time(self):
        """As `ffmpeg -ss 2.5 -c copy` leaves a clip: the sound from 0, the picture later. A tone starts with grey level 60."""
        ff, src, out = h3mac.ffmpeg_exe(), self.dir / "late.mp4", self.dir / "ab.mp4"
        second = self.grey_clip("b.mp4", 34, 72, 34 / 24)
        for mac, late in itertools.product((h3mac, remote_job), (0.0, 0.25, 1.0)):
            with self.subTest(mode=mac.__name__, late=late):
                tone = late + 20 / 24
                subprocess.run([ff, "-y", "-v", "error", "-itsoffset", str(late), "-i", str(self.grey_clip("a.mp4", 72, 0, None)), "-f",
                                "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={late + 3:.6f},"
                                f"volume='gte(t,{tone:.6f})':eval=frame", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                                str(src)], check=True)
                mac.join_clips(src, second, out, 64, 64)
                grey = self.greys(out)
                self.assertEqual(len(grey), round(late * 24) + 72 + 34)
                pcm = array.array("h", subprocess.run([ff, "-v", "error", "-i", str(out), "-f", "s16le", "-ac", "1", "-ar", "48000",
                                                       "-"], capture_output=True, check=True).stdout)
                heard = next(i for i, x in enumerate(pcm) if abs(x) > 1000) / 48000
                shown = next(i for i, x in enumerate(grey) if x - grey[0] > 19.5 * 255 / 219) / 24
                self.assertAlmostEqual(heard, shown, delta=0.06)

    def test_the_tail_ends_on_the_sources_last_frame(self):
        # the sound of a clip made here ends just before or after its last frame
        for mac, sound in itertools.product((h3mac, remote_job), (124 / 24 - 0.012, 124 / 24, 124 / 24 + 0.0083, 1.0)):
            with self.subTest(mode=mac.__name__, sound=sound):
                src, tail = self.grey_clip("a.mp4", 124, 0, sound), self.dir / "tail.mp4"
                mac.conform(src, tail, 64, 64, True, tail=3.0)
                a, b = self.greys(src), self.greys(tail)
                self.assertGreaterEqual(len(b), 22)               # one frame off is 1.16 levels in every frame
                pcm = subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-i", str(tail), "-f", "s16le", "-ac", "1", "-ar", "48000",
                                      "-"], capture_output=True, check=True).stdout   # the model takes the last second of the sound
                self.assertAlmostEqual(len(pcm) / 2 / 48000, len(b) / 24, delta=0.045)
                self.assertLess(sum(abs(x - y) for x, y in zip(a[-22:], b[-22:])) / 22, 0.5)

    def test_conform_and_join_make_one_longer_clip(self):
        tail, full = self.dir / "tail.mp4", self.dir / "full.mp4"
        h3mac.conform(self.dir / "prev.mp4", tail, 480, 864, True, tail=3.0)
        info, err = h3mac.media_check(tail)
        self.assertIsNone(err)
        self.assertAlmostEqual(info["duration"], 3.0, delta=0.15)
        h3mac.join_clips(self.dir / "prev.mp4", tail, full, 480, 864)
        info, err = h3mac.media_check(full)
        self.assertIsNone(err)
        self.assertAlmostEqual(info["duration"], 8.0, delta=0.2)


TTS_PROMPT = """subject_definitions:
<Subject 1> is an adult woman.

detailed_description:
[Shot 1] <Subject 1> (S1) speaks calmly, <d>[Mandarin] 今天的天氣很好，我們一起去公園散步吧。</d>
"""


@unittest.skipUnless(h3mac.ffmpeg_exe(), "no ffmpeg on this machine")
class TTS(unittest.TestCase):
    """type tts on the 32x32 canvas: sound only, voices as <Audio N>, the lead-in cut (weights check stubbed)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-tts-"))
        ff = h3mac.ffmpeg_exe()
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=4", str(self.dir / "v.wav")],
                       check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24:duration=1",
                        str(self.dir / "mute.mp4")], check=True)
        self._ready, self._tw2s = h3mac.ref_ready, h3mac.tw2s_batch
        h3mac.ref_ready = lambda: True
        table = {"今天的天氣很好，我們一起去公園散步吧。": "今天的天气很好，我们一起去公园散步吧。", "嗯。": "嗯。"}
        h3mac.tw2s_batch = lambda texts: [table[t] for t in texts]

    def tearDown(self):
        h3mac.ref_ready, h3mac.tw2s_batch = self._ready, self._tw2s
        shutil.rmtree(self.dir, ignore_errors=True)

    def job(self, **kw):
        return dict({"id": "line01", "type": "tts", "prompt": TTS_PROMPT, "seed": 5}, **kw)

    def test_a_jobs_pronunciations_reach_only_the_spoken_text(self):
        line = TTS_PROMPT.replace("今天的天氣很好，我們一起去公園散步吧。", "犇鑫科技幫你省錢。")
        said = {"犇": "奔", "犇鑫": "奔新", "省钱": "省前"}
        h3mac.tw2s_batch = lambda texts: [t.replace("幫", "帮").replace("錢", "钱") for t in texts]
        plain = h3mac.plan_job(self.job(prompt=line), "preview", base=self.dir)
        self.assertIn("犇鑫科技帮你省钱。", plain["prompt"])
        p = h3mac.plan_job(self.job(prompt=line, pronounce=said), "preview", base=self.dir)
        self.assertIn("奔新科技帮你省前。", p["prompt"])                 # after the conversion, the longest name first
        self.assertEqual(p["prompt"].split("detailed_description")[0], plain["prompt"].split("detailed_description")[0])
        self.assertEqual(p["seconds"], plain["seconds"])
        h3mac.tw2s_batch = lambda texts: None                           # without OpenCC too
        self.assertIn("奔新科技幫你省錢。", h3mac.plan_job(self.job(prompt=line, pronounce=said), "preview", base=self.dir)["prompt"])
        for wrong in (["犇"], {"犇": 1}, "奔"):
            self.assertIn("skip", h3mac.plan_job(self.job(prompt=line, pronounce=wrong), "preview", base=self.dir))

    def test_a_line_is_the_colab_prompt_on_a_32x32_sound_only_run(self):
        p = h3mac.plan_job(self.job(), "preview", base=self.dir)
        self.assertNotIn("skip", p)
        self.assertEqual((p["width"], p["height"]), (32, 32))
        want, chars = h3mac.G.tts_prompt(TTS_PROMPT, lead=True, convert=lambda t: t.replace("天氣", "天气").replace(
            "們", "们").replace("園", "园"))
        self.assertEqual(p["prompt"], want)                   # h3graph's lead-in and Simplified dialogue
        self.assertIn("<d>[Mandarin] 嗯。</d>", p["prompt"])
        self.assertTrue(p["tw2s"])
        self.assertEqual(p["seconds"], h3mac.G.tts_seconds(chars, None, True))  # 17 characters -> 5.1 s
        self.assertEqual(p["seconds"], 5.1)
        self.assertEqual(p["frames"], 124)
        cmd = h3mac.engine_cmd(p, Path("/x/line01.wav"), Path("/x/p.json"))
        s = " ".join(cmd)
        for flag in ("--audio-only", "--resolution 32x32", f"--steps {h3mac.TTS_STEPS}", "--duration 5.1", "--seed 5",
                     "--text-encoder-fast-stream", "--adaln-disk-cache", "--lora-fused-swiglu", "--lora-fused-residual",
                     "--adaln-affine-metal", "--sdpa-serial-heads 0"):
            self.assertIn(flag, s)
        self.assertEqual(cmd[cmd.index("--output") + 1], "/x/line01.wav")
        for flag in ("--require-muxed-mp4", "--ref-audio", "--video-vae-dtype", "--ref-image", "--forward-profile-json",
                     "/x/p.json", "--lora-fused-qkv"):  # the Ref2V LoRA has no separate q/k/v targets
            self.assertNotIn(flag, cmd)

    def test_the_4bit_voice_dit_is_used_when_it_is_there(self):
        manifest = h3mac.read_manifest(h3mac.TTS_Q4_MANIFEST)
        self.assertEqual(len(manifest), 16)                      # config, index, quant_config, 13 shards
        self.assertIn("quant_config.json", manifest)
        self.assertFalse(h3mac.tts_q4_ready())                   # nothing built in the test home
        p = h3mac.plan_job(self.job(), "preview", base=self.dir)
        cmd = h3mac.engine_cmd(p, Path("/x/o.wav"), Path("/x/p.json"))
        self.assertEqual(cmd[cmd.index("--transformer") + 1], str(h3mac.REF_TRANSFORMER))
        self.assertNotIn("--dit-resident-gb", cmd)
        self.assertEqual(p["estimate_s"], h3mac.TTS_EST_S[False])
        for rel in manifest:
            (h3mac.TTS_Q4 / rel).parent.mkdir(parents=True, exist_ok=True)
            (h3mac.TTS_Q4 / rel).write_bytes(b"")
        try:
            p = h3mac.plan_job(self.job(), "preview", base=self.dir)
            cmd = h3mac.engine_cmd(p, Path("/x/o.wav"), Path("/x/p.json"))
            self.assertEqual(cmd[cmd.index("--transformer") + 1], str(h3mac.TTS_Q4))
            self.assertEqual(cmd[cmd.index("--dit-resident-gb") + 1], str(h3mac.TTS_Q4_RESIDENT_GB))
            self.assertEqual(p["estimate_s"], h3mac.TTS_EST_S[True])
            # a drive job (a picture is made) never takes the 4-bit DiT
        finally:
            shutil.rmtree(h3mac.TTS_Q4, ignore_errors=True)

    def test_voices_become_audio_references_in_order(self):
        (self.dir / "out").mkdir()
        shutil.copy(self.dir / "v.wav", self.dir / "out" / "first.wav")
        p = h3mac.plan_job(self.job(voices=["v.wav", "@first"]), "preview", base=self.dir, batch_ids=["first"])
        self.assertEqual(p["task"], "Ref2VA")
        cmd = h3mac.engine_cmd(p, Path("/x/o.wav"), Path("/x/p.json"))
        self.assertEqual([cmd[i + 1] for i, c in enumerate(cmd) if c == "--ref-audio"],
                         [str((self.dir / "v.wav").resolve()), str((self.dir / "out" / "first.wav").resolve())])
        self.assertEqual(cmd[cmd.index("--transformer") + 1], str(h3mac.REF_TRANSFORMER))

    def test_a_voice_from_a_job_not_made_yet_is_planned_when_it_runs(self):
        p = h3mac.plan_job(self.job(voices=["@first"]), "preview", base=self.dir, batch_ids=["first"])
        self.assertTrue(p.get("deferred"))

    def test_what_a_voice_cannot_be_is_a_skip(self):
        for voices, why in ((["nope.wav"], "找不到"), (["mute.mp4"], "聲音")):
            with self.subTest(voices):
                self.assertIn(why, h3mac.plan_job(self.job(voices=voices), "preview", base=self.dir)["skip"])

    def test_seconds_far_above_the_lines_need_warns_of_invented_speech(self):
        need = h3mac.plan_job(self.job(), "preview", base=self.dir)["seconds"]           # 5.1 s for 17 characters
        self.assertFalse(any("seconds" in w for w in h3mac.plan_job(self.job(), "preview", base=self.dir)["warnings"]))
        ok = h3mac.plan_job(self.job(seconds=round(need * 1.2, 2)), "preview", base=self.dir)
        self.assertFalse(any("seconds" in w for w in ok["warnings"]))
        long = h3mac.plan_job(self.job(seconds=15), "preview", base=self.dir)
        self.assertEqual(long["seconds"], 15.0)                                             # still honoured
        self.assertTrue(any("seconds 15" in w and "不要寫 seconds" in w for w in long["warnings"]))

    def test_without_opencc_the_line_goes_as_written_with_a_warning(self):
        h3mac.tw2s_batch = lambda texts: None
        p = h3mac.plan_job(self.job(), "preview", base=self.dir)
        self.assertIn("天氣", p["prompt"])
        self.assertFalse(p["tw2s"])
        self.assertTrue(any("OpenCC" in w for w in p["warnings"]))

    def test_the_lead_in_is_cut_at_the_silence_after_it(self):
        ff = h3mac.ffmpeg_exe()
        raw = self.dir / "raw.wav"
        # 0.5 s silence, a 0.15 s 嗯, 1.3 s silence, then the line: this stack's timing (the Colab thresholds miss it)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=32000:cl=stereo:d=0.5", "-f", "lavfi", "-i",
                        "sine=frequency=200:sample_rate=32000:duration=0.15", "-f", "lavfi", "-i",
                        "anullsrc=r=32000:cl=stereo:d=1.3", "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=32000:duration=2",
                        "-filter_complex", "[1]aformat=channel_layouts=stereo[b];[3]aformat=channel_layouts=stereo[d];"
                        "[0][b][2][d]concat=n=4:v=0:a=1", "-c:a", "pcm_s16le", str(raw)], check=True)
        db = h3mac.G.level_curve(raw)
        self.assertIsNone(h3mac.G.lead_cut(db))                        # Colab's thresholds: no lead found
        cut = h3mac.G.lead_cut(db, **h3mac.TTS_LEAD_CUT)
        self.assertAlmostEqual(cut, 1.91, delta=0.03)
        out = self.dir / "out"
        out.mkdir()
        plan = h3mac.plan_job(self.job(), "preview", base=self.dir)
        proc = __import__("types").SimpleNamespace(returncode=0)
        log = self.dir / "e.log"
        log.write_text("x", encoding="utf-8")
        r = h3mac.tts_result(self.job(), plan, proc, log, raw, out, 0.0)
        self.assertEqual(r["status"], "done")
        self.assertEqual(r["file"], "line01.wav")
        self.assertEqual(r["lead_cut"], round(cut, 2))
        self.assertAlmostEqual(r["duration"], 3.95 - round(cut, 2), delta=0.05)
        self.assertEqual(r["type"], "tts")
        # an eaten lead: the first sound is a 0.7 s phrase, not a 嗯, so nothing is cut off the line
        eaten = self.dir / "eaten.wav"
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=32000:cl=stereo:d=0.3", "-f", "lavfi", "-i",
                        "sine=frequency=200:sample_rate=32000:duration=0.7", "-f", "lavfi", "-i",
                        "anullsrc=r=32000:cl=stereo:d=0.9", "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=32000:duration=2",
                        "-filter_complex", "[1]aformat=channel_layouts=stereo[b];[3]aformat=channel_layouts=stereo[d];"
                        "[0][b][2][d]concat=n=4:v=0:a=1", "-c:a", "pcm_s16le", str(eaten)], check=True)
        self.assertIsNone(h3mac.G.lead_cut(h3mac.G.level_curve(eaten), **h3mac.TTS_LEAD_CUT))
        r = h3mac.tts_result(self.job(id="line02"), plan, proc, log, eaten, out, 0.0)
        self.assertNotIn("lead_cut", r)
        self.assertIn("lead-in not found", r["warning"])
        # the line starting at once (a 0.34 s word from 0.05 s, a short gap, more words): the first word is not a
        # lead-in. The level-curve head of a real clip like that: 0.05 s quiet, 0.34 s sound, 0.04 s quiet, ...
        q, l = -80.0, -10.0
        at_once = [q] * 5 + [l] * 34 + [q] * 4 + [l] * 30 + [q] * 10 + [l] * 120 + [q] * 50
        self.assertIsNone(h3mac.G.lead_cut(at_once, **h3mac.TTS_LEAD_CUT))
        self.assertIsNotNone(h3mac.G.lead_cut([q] * 50 + [l] * 15 + [q] * 130 + [l] * 200, **h3mac.TTS_LEAD_CUT))
        # an early lead (a 0.17 s 嗯 from 0.09 s, then 0.8 s of silence) is still the lead: cut before the line
        early = [q] * 9 + [l] * 17 + [q] * 81 + [l] * 41 + [q] * 2 + [l] * 120 + [q] * 50
        self.assertAlmostEqual(h3mac.G.lead_cut(early, **h3mac.TTS_LEAD_CUT), 1.03, places=6)
        click = [q] * 9 + [l] * 17 + [q] + [l] + [q] * 81 + [l] * 41 + [q] * 2 + [l] * 120 + [q] * 50  # 10 ms click
        self.assertAlmostEqual(h3mac.G.lead_cut(click, **h3mac.TTS_LEAD_CUT), 1.05, places=6)
        # a 30 ms click inside the pause after the lead (the regression line: 嗯 0.50-0.88 s, click 1.32 s, line
        # 1.98 s) does not end the pause; a 40 ms sound does, and so does a click with < 0.25 s of quiet after it
        mid = [q] * 50 + [l] * 38 + [q] * 44 + [l] * 3 + [q] * 63 + [l] * 150 + [q] * 50
        self.assertAlmostEqual(h3mac.G.lead_cut(mid, **h3mac.TTS_LEAD_CUT), 1.94, places=6)
        no_rule = {k: v for k, v in h3mac.TTS_LEAD_CUT.items() if k != "max_click"}
        self.assertAlmostEqual(h3mac.G.lead_cut(mid, **no_rule), 1.28, places=6)
        word = [q] * 50 + [l] * 38 + [q] * 44 + [l] * 4 + [q] * 63 + [l] * 150 + [q] * 50
        self.assertAlmostEqual(h3mac.G.lead_cut(word, **h3mac.TTS_LEAD_CUT), 1.28, places=6)
        close = [q] * 50 + [l] * 38 + [q] * 44 + [l] * 3 + [q] * 20 + [l] * 150 + [q] * 50
        self.assertAlmostEqual(h3mac.G.lead_cut(close, **h3mac.TTS_LEAD_CUT), 1.28, places=6)
        # a clipped 嗯 (0.11 s at 0.59 s, then 1.18 s of quiet, as measured): still the lead; a short first word
        # followed by an ordinary pause (0.27 s) is not, and without short_lead nothing changes
        short = [q] * 59 + [l] * 11 + [q] * 118 + [l] * 150 + [q] * 50
        self.assertAlmostEqual(h3mac.G.lead_cut(short, **h3mac.TTS_LEAD_CUT), 1.84, places=6)
        self.assertIsNone(h3mac.G.lead_cut(short, **{k: v for k, v in h3mac.TTS_LEAD_CUT.items() if k != "short_lead"}))
        word = [q] * 59 + [l] * 11 + [q] * 27 + [l] * 150 + [q] * 50
        self.assertIsNone(h3mac.G.lead_cut(word, **h3mac.TTS_LEAD_CUT))


@unittest.skipUnless(h3mac.ffmpeg_exe(), "no ffmpeg on this machine")
class Drive(unittest.TestCase):
    """drive_audio: the recording locked into the clip and given as <Audio 1> (weights check stubbed)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-drive-"))
        ff = h3mac.ffmpeg_exe()
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3.4", str(self.dir / "rec.wav")],
                       check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=20", str(self.dir / "song.wav")],
                       check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=540x960:duration=1", "-frames:v", "1",
                        str(self.dir / "face.png")], check=True)
        subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:rate=24:duration=3", "-f", "lavfi",
                        "-i", "sine=duration=3", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        str(self.dir / "dance.mp4")], check=True)
        self._ready = h3mac.ref_ready
        h3mac.ref_ready = lambda: True

    def tearDown(self):
        h3mac.ref_ready = self._ready
        shutil.rmtree(self.dir, ignore_errors=True)

    def job(self, **kw):
        return dict({"id": "sing01", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P", "seed": 9,
                     "inputs": ["face.png"], "drive_audio": "rec.wav",
                     "prompt": "@圖片1 sings @音訊1 to the camera, close-up."}, **kw)

    def test_the_recording_is_locked_and_is_audio_1(self):
        p = h3mac.plan_job(self.job(), "preview", base=self.dir)
        self.assertNotIn("skip", p)
        self.assertEqual(p["task"], "Ref2VA")
        self.assertEqual(p["seconds"], 3.4)                        # the recording's length
        self.assertEqual(p["prompt"], "<Picture 1> sings <Audio 1> to the camera, close-up.")
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        rec = str((self.dir / "rec.wav").resolve())
        self.assertEqual([cmd[i + 1] for i, c in enumerate(cmd) if c == "--ref-audio"], [rec])
        self.assertEqual(cmd[cmd.index("--drive-audio") + 1], rec)
        self.assertEqual(len([c for c in cmd if c == "--ref-image"]), 1)
        self.assertEqual(cmd[cmd.index("--transformer") + 1], str(h3mac.REF_TRANSFORMER))
        self.assertIn("--require-muxed-mp4", cmd)
        import h3mac_audio as A
        with unittest.mock.patch.object(h3mac, "int8_ready", lambda: True), \
                unittest.mock.patch.object(A, "ref_w8a8_on", lambda h: True):
            five = h3mac.plan_job(self.job(drive_audio="song.wav", seconds=5), "preview", base=self.dir)
        self.assertEqual(five["seconds"], 5)
        self.assertAlmostEqual(five["estimate_s"], 277, delta=12)   # M6 24 GB, W8A8 store: 277 s measured
        s = " ".join(cmd)                                          # the same-output speedups, with their caches
        self.assertIn(" ".join(h3mac.DRIVE_SAME_OUTPUT), s)
        self.assertIn(" ".join(h3mac.DRIVE_FAST_VAE), s)
        self.assertIn(f"--adaln-disk-cache {h3mac.CACHE / 'adaln'}", s)
        self.assertIn(f"--video-vae-param-cache {h3mac.CACHE / 'vae-param'}", s)
        orig = h3mac.total_memory_gb
        try:
            for total, resident in ((24, False), (None, False), (256, True)):  # only a Mac with the memory keeps blocks
                h3mac.total_memory_gb = lambda: total
                c = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
                self.assertEqual("--dit-resident-gb" in c, resident)
                self.assertEqual(c[c.index("--memory-limit-gb") + 1],
                                 "64" if resident else f"{p['profile']['memory_limit_gb']:g}")
            big = dict(p, width=720, height=1280)                       # 720P was not measured: streamed
            self.assertNotIn("--dit-resident-gb", h3mac.engine_cmd(big, Path("/x/o.mp4"), Path("/x/p.json")))
        finally:
            h3mac.total_memory_gb = orig
        plain = h3mac.engine_cmd(h3mac.plan_job(self.job(drive_audio=None, prompt="@圖片1 waves."), "preview",
                                                base=self.dir), Path("/x/o.mp4"), Path("/x/p.json"))
        self.assertNotIn("--drive-audio", plain)
        # the bit-identical switches, as above, without the 6 GB buffer cache: 10 s is over DIT_CACHE_MAX_ROWS
        self.assertIn(" ".join(h3mac.sized(h3mac.DRIVE_SAME_OUTPUT, {"dit_cache": False})), " ".join(plain))
        for flag in ("--video-vae-tight-tiles", "--dit-resident-gb"):  # no W8A8 store here; blocks are kept for drive only
            self.assertNotIn(flag, plain)

    def test_text_mode_drive_has_only_the_recording_as_reference(self):
        p = h3mac.plan_job(self.job(mode="text", inputs=[], prompt="A singer on a stage sings <Audio 1>."), "preview",
                           base=self.dir)
        self.assertNotIn("skip", p)
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        self.assertNotIn("--ref-image", cmd)
        self.assertIn("--drive-audio", cmd)
        self.assertEqual(len([c for c in cmd if c == "--ref-audio"]), 1)
        self.assertEqual((p["steps"], cmd[cmd.index("--steps") + 1]), (5, "5"))   # four forwards of the 4-step adapter: two spoil the face
        self.assertFalse(any("pdmd" in str(c) for c in cmd))

    def test_a_voice_line_of_the_same_batch_drives_a_clip(self):
        """tts -> drive_audio in one batch: "@line01" is planned once out/line01.wav exists (deferred before)."""
        ids = ["line01", "sing01"]
        job = self.job(drive_audio="@line01")
        p = h3mac.plan_job(job, "preview", base=self.dir, batch_ids=ids)
        self.assertTrue(p.get("deferred"))
        (self.dir / "out").mkdir(exist_ok=True)
        shutil.copy(self.dir / "rec.wav", self.dir / "out" / "line01.wav")
        p = h3mac.plan_job(job, "preview", base=self.dir, batch_ids=ids)
        self.assertNotIn("deferred", p)
        self.assertEqual(p["kind"], "drive")
        self.assertEqual(Path(p["drive"]).name, "line01.wav")

    def test_a_picture_and_a_voice_line_of_the_same_batch_make_a_clip(self):
        """image + tts -> a lip-synced clip of that character, all in one batch (the picture used to be "not found")."""
        ids = ["char01", "line01", "sing01"]
        job = self.job(drive_audio="@line01", inputs=["@char01"], prompt="@圖片1 sings @音訊1.")
        self.assertTrue(h3mac.plan_job(job, "preview", base=self.dir, batch_ids=ids).get("deferred"))
        (self.dir / "out").mkdir(exist_ok=True)
        shutil.copy(self.dir / "rec.wav", self.dir / "out" / "line01.wav")
        p = h3mac.plan_job(job, "preview", base=self.dir, batch_ids=ids)      # the line is there, the picture is not yet
        self.assertTrue(p.get("deferred"), p.get("skip"))
        shutil.copy(self.dir / "face.png", self.dir / "out" / "char01.png")
        p = h3mac.plan_job(job, "preview", base=self.dir, batch_ids=ids)
        self.assertEqual((p.get("skip"), p.get("deferred"), p.get("kind")), (None, None, "drive"))
        self.assertEqual(len(p["ref_images"]), 1)
        self.assertIn("skip", h3mac.plan_job(dict(job, inputs=["@nobody"]), "preview", base=self.dir, batch_ids=ids))

    def test_a_long_song_is_cut_to_15_seconds(self):
        p = h3mac.plan_job(self.job(drive_audio="song.wav"), "preview", base=self.dir)
        self.assertEqual(p["seconds"], 15.0)
        self.assertTrue(any("15" in w for w in p["warnings"]))

    def test_a_sounded_reference_video_moves_the_recording_label(self):
        p = h3mac.plan_job(self.job(inputs=["face.png", "dance.mp4"],
                                    prompt="@圖片1 dances like @影片1 and sings @音訊1."), "preview", base=self.dir)
        self.assertNotIn("skip", p)
        self.assertIn("sings <Audio 2>", p["prompt"])              # <Audio 1> is the reference video's own sound
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        self.assertIn("--ref-video", cmd)

    def test_what_the_colab_route_refuses_is_refused_here_too(self):
        cases = {"frames": self.job(mode="frames", first="face.png", inputs=[]),
                 "extend": self.job(extend="dance.mp4"),
                 "audio input": self.job(inputs=["face.png", "rec.wav"]),
                 "not audio": self.job(drive_audio="face.png"),
                 "missing": self.job(drive_audio="nope.wav")}
        for name, job in cases.items():
            with self.subTest(name):
                self.assertIn("skip", h3mac.plan_job(job, "preview", base=self.dir))
        self.assertIn("frames", h3mac.plan_job(cases["frames"], "preview", base=self.dir)["skip"])
        self.assertIn("extend", h3mac.plan_job(cases["extend"], "preview", base=self.dir)["skip"])


@unittest.skipUnless(h3mac.ffmpeg_exe(), "no ffmpeg on this machine")
class Frames(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-kf-"))
        for name, size in (("a.png", "960x540"), ("b.png", "540x960")):
            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:duration=1",
                            "-frames:v", "1", str(self.dir / name)], check=True)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_first_frame_job_becomes_i2va_with_the_keyframe_canvas(self):
        job = text_job(mode="frames", first="a.png", aspect="auto")
        p = h3mac.plan_job(job, "preview", base=self.dir)
        self.assertNotIn("skip", p)
        self.assertEqual(p["task"], "I2VA")
        self.assertEqual((p["width"], p["height"]), (864, 480))  # 480P with the 16:9 keyframe's aspect
        self.assertTrue(p["prompt"].startswith("For the target video, at 0.00 seconds"))
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        kf = Path(cmd[cmd.index("--image") + 1])
        self.assertEqual(h3mac.image_size(kf), (864, 480))  # the engine gets the canvas-sized keyframe
        self.assertEqual(cmd[cmd.index("--anchor") + 1], "first")
        self.assertTrue(cmd[cmd.index("--vision-encoder") + 1].endswith("FL2VA/text_encoder"))
        self.assertTrue(cmd[cmd.index("--text-encoder") + 1].endswith(h3mac.TE4))
        self.assertGreater(p["estimate_s"], h3mac.plan_job(text_job(), "preview")["estimate_s"])

    def test_first_and_last_become_fl2va_in_order(self):
        p = h3mac.plan_job(text_job(mode="frames", first="a.png", last="b.png"), "preview", base=self.dir)
        self.assertEqual(p["task"], "FL2VA")
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        anchors = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--anchor"]
        self.assertEqual(anchors, ["first", "last"])
        self.assertIn("aligns with the 5.17-second mark", p["prompt"])  # 124 frames: the clip's real length
        for path, anchor in p["images"]:
            self.assertEqual(h3mac.image_size(path), (864, 480), anchor)  # portrait last frame cover-cropped

    def test_exif_rotated_jpeg_sets_a_portrait_canvas(self):
        """A phone JPEG stored landscape with EXIF orientation 6 is a portrait picture (the engine applies
        exif_transpose); the canvas for aspect auto must follow the picture, not the stored pixels."""
        import struct
        jpg = self.dir / "phone.jpg"
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=960x540:duration=1",
                        "-frames:v", "1", str(jpg)], check=True)
        data = jpg.read_bytes()  # insert an APP1 Exif segment with Orientation = 6 after SOI
        tiff = b"MM\x00\x2a" + struct.pack(">I", 8) + struct.pack(">H", 1) + struct.pack(">HHII", 0x0112, 3, 1, 6 << 16) + b"\x00" * 4
        app1 = b"Exif\x00\x00" + tiff
        jpg.write_bytes(data[:2] + b"\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1 + data[2:])
        self.assertEqual(h3mac.image_size(jpg), (960, 540))  # the header still says landscape
        p = h3mac.plan_job(text_job(mode="frames", first="phone.jpg", aspect="auto"), "preview", base=self.dir)
        self.assertEqual((p["width"], p["height"]), (480, 864))

    def test_missing_or_unreadable_keyframes_are_skipped(self):
        self.assertIn("skip", h3mac.plan_job(text_job(mode="frames", first="@frame01"), "preview", base=self.dir))
        (self.dir / "bad.png").write_bytes(b"not a picture")
        self.assertIn("skip", h3mac.plan_job(text_job(mode="frames", first="bad.png"), "preview", base=self.dir))
        self.assertIn("skip", h3mac.plan_job(text_job(mode="frames"), "preview", base=self.dir))  # no keyframe
        p = h3mac.plan_job(text_job(mode="frames", first="a.png", drive_audio="x.wav"), "preview", base=self.dir)
        self.assertIn("skip", p)

    def test_keyframe_match_reads_psnr_and_ssim(self):
        f = self.dir / "clip.mp4"
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-loop", "1", "-i", str(self.dir / "a.png"), "-t", "1",
                        "-r", "24", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(f)], check=True)
        m = h3mac.keyframe_match(f, self.dir / "a.png", 0, 960, 540)  # noqa: the same picture
        self.assertGreater(m["psnr_db"], 25)  # yuv420p + x264 of a test pattern
        self.assertGreater(m["ssim"], 0.9)
        other = h3mac.keyframe_match(f, self.dir / "b.png", 0, 960, 540)
        self.assertLess(other["psnr_db"], m["psnr_db"])


class Command(unittest.TestCase):
    def test_every_switch_is_explicit(self):
        plan = h3mac.plan_job(text_job(), "quality")
        cmd = h3mac.engine_cmd(plan, Path("/x/out.mp4"), Path("/x/p.json"))
        s = " ".join(cmd)
        self.assertEqual(cmd[2], PROMPT)  # the prompt is one argv item, never split by a shell
        for flag in ("--checkpoint", "--transformer", "--text-encoder", "--turbo-lora", "--low-memory",
                     "--stream-blocks", "--require-muxed-mp4", "--ffmpeg"):
            self.assertIn(flag, cmd)
        self.assertNotIn("--forward-profile-json", cmd)         # it costs time: only for whoever measures the engine
        with unittest.mock.patch.dict(os.environ, H3MAC_PROFILE="1"):
            self.assertEqual(h3mac.engine_cmd(plan, Path("/x/out.mp4"), Path("/x/p.json")),
                             cmd[:cmd.index("--output")] + ["--forward-profile-json", "/x/p.json"] + cmd[cmd.index("--output"):])
        p = h3mac.PROFILES["quality"]
        self.assertIn(f"--steps {p['steps']}", s)
        self.assertIn(f"--stream-block-group-size {p['group']}", s)
        self.assertIn("--block-cache" if p["block_cache"] else "--no-block-cache", cmd)
        self.assertIn(f"--memory-limit-gb {p['memory_limit_gb']:g}", s)
        self.assertEqual("--memory-pressure-guard" in cmd, p["guard"])
        self.assertIn("--resolution 864x480", s)
        self.assertIn("--duration 5 ", s)
        self.assertIn("--seed 7", s)
        self.assertIn("--dense-dequant-profile off", s)
        self.assertIn(f"--video-vae-dtype {p['vae']}", s)
        self.assertTrue(cmd[1].endswith("scripts/generate.py"))
        self.assertNotIn("--turbo-lora-alpha", cmd)  # the native MLX adapter records alpha=rank


    def test_downloads_are_pinned_and_take_one_include_flag_per_pattern(self):
        for asset in h3mac.ASSETS:
            cmd = [str(c) for c in h3mac.hf_download_cmd(asset)]
            self.assertEqual(cmd[cmd.index("--revision") + 1], asset[2])
            self.assertRegex(asset[2], r"^[0-9a-f]{40}$")
            pats = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--include"]
            self.assertEqual(pats, list(asset[3] or []))
            self.assertFalse(any(c.startswith("FL2VA/") and cmd[i - 1] != "--include" for i, c in enumerate(cmd)))
        self.assertIn("FL2VA/model_index.json", h3mac.ASSETS[0][3])


class Run(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-job-"))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def manifest(self, jobs):
        p = self.dir / "manifest.json"
        p.write_text(json.dumps({"jobs": jobs}, ensure_ascii=False), encoding="utf-8")
        return p

    def args(self, path, **kw):
        import argparse
        return argparse.Namespace(manifest=str(path), confirmed=kw.get("confirmed", False), force=False,
                                  profile=kw.get("profile", "preview"))

    def test_a_batch_of_only_unsupported_jobs_writes_skipped_results(self):
        (self.dir / "inputs").mkdir()
        (self.dir / "inputs" / "a.png").write_bytes(b"png")
        path = self.manifest([{"id": "line01", "type": "tts", "prompt": "hello"},
                              text_job(id="shot02", mode="frames", first="inputs/a.png")])
        h3mac.run(self.args(path))
        res = json.loads((self.dir / "out" / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(set(res), {"line01", "shot02"})
        for v in res.values():
            self.assertEqual(v["status"], "skipped")
            self.assertTrue(v["reason"])
        # a kind this Mac cannot make is marked for services (counted apart from failures); a bad input is not
        self.assertTrue(res["line01"].get("unsupported"))
        self.assertNotIn("unsupported", res["shot02"])

    def test_two_videos_need_confirmation(self):
        path = self.manifest([text_job(id="a"), text_job(id="b")])
        with self.assertRaises(SystemExit) as e:
            h3mac.run(self.args(path))
        self.assertIn("--confirmed", str(e.exception))

    def test_summary_names_the_skipped_jobs(self):
        path = self.manifest([text_job(id="a"), {"id": "pic", "type": "image", "prompt": "x"}])
        m, _ = h3mac.load_manifest(path)
        plans = {j["id"]: h3mac.plan_job(j, "preview") for j in m["jobs"]}
        line = h3mac.spec_summary(m, plans, "preview")
        self.assertIn("影片 1 支", line)
        self.assertIn("pic", line)

    def test_a_field_nobody_reads_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            h3mac.load_manifest(self.manifest([text_job(id="a"), text_job(id="b", mode="ref", extends="a", author="me")]))
        self.assertIn("b：不認得欄位 extends，是不是 extend？", str(e.exception))
        self.assertIn("b：不認得欄位 author（", str(e.exception))
        m, _ = h3mac.load_manifest(self.manifest([text_job(id="a", _note="scene 3")]))
        self.assertEqual(m["jobs"][0]["id"], "a")

    def test_a_name_nobody_reads_at_the_top_is_refused(self):
        path = self.manifest([text_job(id="a")])
        m = json.loads(Path(path).read_text(encoding="utf-8"))
        Path(path).write_text(json.dumps(dict(m, modelset="official", author="me")), encoding="utf-8")
        with self.assertRaises(SystemExit) as e:
            h3mac.load_manifest(path)
        self.assertIn("manifest：不認得欄位 modelset，是不是 model_set？", str(e.exception))
        self.assertIn("manifest：不認得欄位 author（", str(e.exception))
        top = dict(m, gpu="L4", stop_on_error=False, model_set="default", install_pictures=True, name="x", _note="scene 3")
        Path(path).write_text(json.dumps(top), encoding="utf-8")
        self.assertEqual(h3mac.load_manifest(path)[0]["jobs"][0]["id"], "a")

    def test_every_documented_field_is_known(self):
        import h3run
        text = (ROOT / "h3-multimodal-colab" / "references" / "manifest.md").read_text(encoding="utf-8").split("## 欄位")[1].split("\n## ")[0]
        names = [n for row in re.findall(r"(?m)^\| (`.*?) \|", text) for n in re.findall(r"`(\w+)`", row)]
        self.assertGreater(len(names), 18)
        self.assertEqual(sorted(set(names) ^ set(h3run.FIELDS)), [])
        top = re.search(r"最外層也一樣，只認得 (.*?)。", text)[1]
        self.assertEqual(sorted(set(re.findall(r"`(\w+)`", top)) ^ set(h3run.TOP)), [])

    def test_broken_manifest_is_refused_like_the_other_modes(self):
        path = self.manifest([text_job(id="bad id")])
        with self.assertRaises(SystemExit):
            h3mac.run(self.args(path))


class Again(unittest.TestCase):
    def test_a_continued_clip_finds_its_finished_source(self):
        """A batch that was stopped after its first clip and is run again: the source named by its plain id, by @id, or as a file."""
        import h3run
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "out").mkdir()
            (Path(d) / "out" / "shot01.mp4").write_bytes(b"x")
            for name, want in (("shot01", "out/shot01.mp4"), ("@shot01", "out/shot01.mp4"), ("other.mp4", "other.mp4"), ("shot03", "shot03")):
                jobs = [{"id": "shot01", "type": "video"}, {"id": "shot02", "type": "video", "extend": name}]
                with self.subTest(extend=name), contextlib.redirect_stdout(io.StringIO()):
                    left = h3run.skip_finished({"jobs": jobs}, Path(d), False)["jobs"]
                    self.assertEqual([(j["id"], j["extend"]) for j in left], [("shot02", want)])


class Caps(unittest.TestCase):
    def setUp(self):
        self.saved = {t: h3mac.__dict__.get(f"{t}_ready") for t in h3mac.CAP_TYPES}

    def tearDown(self):
        for t, f in self.saved.items():
            if f is None:
                h3mac.__dict__.pop(f"{t}_ready", None)
            else:
                setattr(h3mac, f"{t}_ready", f)

    def test_types_without_a_ready_probe_are_not_offered(self):
        for t in h3mac.CAP_TYPES:
            h3mac.__dict__.pop(f"{t}_ready", None)
        c = h3mac.capabilities()
        self.assertEqual(set(c["types"]), {"video", "image", "tts", "drive_audio"})
        self.assertEqual(c["engine_pin"], h3mac.ENGINE_COMMIT)
        for t in h3mac.CAP_TYPES:
            self.assertFalse(c["types"][t]["ok"])
            self.assertTrue(c["types"][t]["reason"])

    def test_a_ready_probe_offers_its_type_only_with_the_pinned_engine(self):
        h3mac.image_ready = lambda: (True, None)
        h3mac.tts_ready = lambda: (False, "no weights")
        h3mac.drive_audio_ready = lambda: 1 / 0
        real = h3mac.engine_ready
        try:
            h3mac.engine_ready = lambda: (True, None)
            c = h3mac.capabilities()["types"]
            self.assertEqual(c["image"], {"ok": True})
            self.assertEqual(c["tts"], {"ok": False, "reason": "no weights"})
            self.assertFalse(c["drive_audio"]["ok"])               # a broken probe hides only its own type
            self.assertIn("ZeroDivisionError", c["drive_audio"]["reason"])
            h3mac.engine_ready = lambda: (False, "engine mismatch")
            c = h3mac.capabilities()["types"]
            self.assertEqual(c["image"], {"ok": False, "reason": "engine mismatch"})
            self.assertFalse(c["video"]["ok"])
        finally:
            h3mac.engine_ready = real

    def test_a_bool_probe_works_and_image_names_the_engine_when_that_is_missing(self):
        real_engine, real_img = h3mac.engine_ready, h3mac.image_engine_ready
        try:
            h3mac.engine_ready = lambda: (True, None)
            h3mac.image_ready = lambda: True
            self.assertEqual(h3mac.capabilities()["types"]["image"], {"ok": True})
            h3mac.image_ready = lambda: False
            h3mac.image_engine_ready = lambda: False
            self.assertEqual(h3mac.capabilities()["types"]["image"]["reason"], h3mac.SKIP["image_engine"])
            h3mac.image_engine_ready = lambda: True
            self.assertEqual(h3mac.capabilities()["types"]["image"]["reason"], h3mac.SKIP["image"])
        finally:
            h3mac.engine_ready, h3mac.image_engine_ready = real_engine, real_img

    def test_voice_types_follow_the_ref2va_weights(self):
        real_ready, real_engine = h3mac.ref_ready, h3mac.engine_ready
        try:
            h3mac.engine_ready = lambda: (True, None)
            for have in (True, False):
                h3mac.ref_ready = lambda: have
                c = h3mac.capabilities()["types"]
                for t in ("tts", "drive_audio"):
                    self.assertEqual(c[t]["ok"], have, t)
                    if not have:
                        self.assertIn("setup", c[t]["reason"])
        finally:
            h3mac.ref_ready, h3mac.engine_ready = real_ready, real_engine

    def test_caps_prints_json_through_the_cli(self):
        out = subprocess.run([sys.executable, "-I", str(ROOT / "h3-multimodal-colab" / "scripts" / "h3mac.py"), "caps"],
                             capture_output=True, text=True, env=dict(os.environ, H3MAC_HOME=TMP_HOME), timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        said = json.loads(out.stdout)
        self.assertIn("types", said)
        self.assertIn("from_clip", said["job_fields"])   # what this version reads: an older skill refuses a field it does not know


class Pins(unittest.TestCase):
    def test_manifest_check_finds_changed_and_missing_files(self):
        d = Path(tempfile.mkdtemp())
        (d / "a.py").write_text("print(1)\n")
        (d / "sub").mkdir()
        (d / "sub" / "b.json").write_text("{}")
        lines = "".join(f"{__import__('hashlib').sha256((d / r).read_bytes()).hexdigest()}  {r}\n"
                        for r in ("a.py", "sub/b.json"))
        (d / "M.sha256").write_text(lines)
        m = h3mac.read_manifest(d / "M.sha256")
        self.assertEqual(h3mac.tree_mismatches(d, m), [])
        (d / "a.py").write_text("print(2)\n")
        (d / "sub" / "b.json").unlink()
        self.assertEqual(sorted(h3mac.tree_mismatches(d, m)), ["a.py", "sub/b.json"])
        self.assertIsNone(h3mac.installed_version(d))
        (d / "VERSION").write_text("abc123\n")
        self.assertEqual(h3mac.installed_version(d), "abc123")
        shutil.rmtree(d)

    def test_engine_pin_is_complete(self):
        self.assertRegex(h3mac.ENGINE_BASE, r"^[0-9a-f]{40}$")
        self.assertRegex(h3mac.ENGINE_COMMIT, r"^[0-9a-f]{40}$")
        m = h3mac.read_manifest(h3mac.ENGINE_MANIFEST)
        self.assertIn("scripts/generate.py", m)
        self.assertIn("uv.lock", m)  # the lock decides the MLX build; it must be part of what is verified
        patched, deleted = set(), set()
        for p in sorted(h3mac.PATCHES.glob("*.patch")):  # in order: a later patch may delete an earlier file
            lines = p.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if line.startswith("+++ b/"):
                    name = line[len("+++ b/"):].split("\t")[0]
                    patched.add(name)
                    deleted.discard(name)
                elif line == "+++ /dev/null" and i and lines[i - 1].startswith("--- a/"):
                    deleted.add(lines[i - 1][len("--- a/"):].split("\t")[0])
        self.assertTrue(patched - deleted <= set(m), patched - deleted - set(m))
        self.assertFalse(deleted & set(m), deleted & set(m))


class Check(unittest.TestCase):
    def test_weights_check_reads_only_shard_indexes(self):
        """model_index.json (pipeline config) must not be read as a shard index; a missing shard must be reported."""
        import contextlib, io
        models = Path(TMP_HOME) / "models"
        for folder, _, _, _, need in h3mac.ASSETS:
            for f in need:
                p = models / folder / f
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"weight_map": {"w": "model-00001.safetensors"}})
                             if f.endswith(".safetensors.index.json") else json.dumps({"_class_name": "x"}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = h3mac.check()
        self.assertFalse(ok)
        self.assertIn("model-00001.safetensors", out.getvalue())  # the shard the index names is missing

    def test_slim_deletes_only_what_nothing_reads(self):
        root = Path(tempfile.mkdtemp(prefix="h3mac-slim-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        models = root / "models"
        raw, small = models / "MiniMax-H3/FL2VA/text_encoder", models / h3mac.TE4
        raw.mkdir(parents=True)
        small.mkdir()
        index = "model.safetensors.index.json"
        (raw / index).write_text(json.dumps({"weight_map": {"model.language_model.a": "1.safetensors", "lm_head.weight": "2.safetensors",
                                                            "model.language_model.b": "3.safetensors", "model.visual.a": "3.safetensors"}}))
        for name in "123":
            (raw / f"{name}.safetensors").write_text("x")

        def run(yes=False):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = h3mac.slim(types.SimpleNamespace(yes=yes))
            return code, sorted(f.stem for f in raw.glob("*.safetensors")), out.getvalue()

        def lacks():
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                h3mac.check()
            return sorted(set(re.findall(r"text_encoder/(\d)\.safetensors", out.getvalue())))
        asset = ("MiniMax-H3", "repo", "rev", ["FL2VA/text_encoder/*"], [f"FL2VA/text_encoder/{index}"])
        with unittest.mock.patch.multiple(h3mac, MODELS=models, BF16_TE=raw, ASSETS=[asset]):
            self.assertEqual(run(yes=True)[:2], (0, ["1", "2", "3"]))      # no 4-bit build yet
            (small / "quant_config.json").write_text("{}")
            (small / index).write_text(json.dumps({"metadata": {"total_size": 4}, "weight_map": {"a": "a.safetensors"}}))
            self.assertEqual(run(yes=True)[:2], (0, ["1", "2", "3"]))      # one with a file missing
            (raw / "1.safetensors").rename(root / "1")
            self.assertEqual(lacks(), ["1"])                               # check asks for it as long as setup has to read it
            (root / "1").rename(raw / "1.safetensors")
            (small / "a.safetensors").write_text("x")
            self.assertEqual(run(yes=True)[:2], (0, ["1", "2", "3"]))      # one with a file cut off
            (small / "a.safetensors").write_text("xxxx")
            with unittest.mock.patch.object(h3mac, "KEYFRAME_TE", "bf16"):
                self.assertEqual(run(yes=True)[:2], (0, ["1", "2", "3"]))  # an install that reads the BF16 layers
            self.assertNotIn("--exclude", h3mac.hf_download_cmd(asset))
            code, left, said = run()
            self.assertEqual((code, left, "slim --yes" in said), (0, ["1", "2", "3"], True))      # asked only
            self.assertEqual(run(yes=True)[:2], (0, ["3"]))
            self.assertEqual(lacks(), [])
            cmd = [str(c) for c in h3mac.hf_download_cmd(asset)]
            self.assertEqual([cmd[i + 1] for i, c in enumerate(cmd) if c == "--exclude"], ["FL2VA/text_encoder/1.safetensors", "FL2VA/text_encoder/2.safetensors"])
            self.assertEqual(run(yes=True)[:2], (0, ["3"]))
            (small / "a.safetensors").rename(root / "a")                   # broken later: check names it, setup makes it again
            self.assertFalse(h3mac.te4_ready())
            self.assertNotIn("--exclude", h3mac.hf_download_cmd(asset))
            (root / "a").rename(small / "a.safetensors")
            (raw / "3.safetensors").unlink()
            self.assertEqual(lacks(), ["3"])                               # the vision tower stays asked for

    def test_slim_leaves_another_installs_files_alone(self):
        root = Path(tempfile.mkdtemp(prefix="h3mac-slim-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        (root / "other").mkdir()
        (root / "models").mkdir()
        (root / "other/1.safetensors").write_text("x")
        (root / "models/te").symlink_to(root / "other")
        with unittest.mock.patch.multiple(h3mac, MODELS=root / "models", BF16_TE=root / "models/te", spare_shards=lambda: ["1.safetensors"]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(h3mac.slim(types.SimpleNamespace(yes=True)), 1)
        self.assertTrue((root / "other/1.safetensors").is_file())

    def test_check_names_the_three_forwards_only_where_they_run(self):
        import contextlib, io
        engine, home = h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-chk-"))

        def says(text='"--sigmas-video" "--sharpen" "--sound-lora" "--picture-prompt"', ready=True, **env):
            h3mac.ENGINE, out = FastPath.engine_with(home, text), io.StringIO()
            with unittest.mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out), \
                    unittest.mock.patch.object(h3mac, "adapter_ready", lambda folder, hashes=False: ready):
                h3mac.check()
            self.assertEqual("⚠️ 引擎太舊，不認得 --picture-prompt" in out.getvalue(), ready and "picture-prompt" not in text)
            return "✅ 照片開頭" in out.getvalue(), "⚠️ 照片開頭" in out.getvalue()
        try:
            self.assertEqual(says(), (True, False))
            self.assertEqual(says('"--sigmas-video" "--sharpen" "--sound-lora"'), (False, False))
            self.assertEqual(says(ready=False), (False, True))
            for off in (dict(H3MAC_PICTURE_TURBO="0"), dict(H3MAC_FAST_PATH="0"), dict(text="")):
                self.assertEqual(says(**off), (False, False), off)
        finally:
            h3mac.ENGINE = engine
            shutil.rmtree(home, ignore_errors=True)

    def setup_adapters(self, sh, prepare=lambda old, new: None):
        """setup with everything but the two reference adapters replaced -> (models folder, messages, later steps)."""
        import h3mac_audio
        models, said, built = Path(tempfile.mkdtemp(prefix="h3mac-setup-")), [], []
        self.addCleanup(shutil.rmtree, models)
        old, new = models / "v0.1", models / "v1.0"
        prepare(old, new)
        source = {"repo": "r", "revision": "0", "file": "lora", "sha256": hashlib.sha256(b"lora").hexdigest()}
        with unittest.mock.patch.multiple(
                h3mac, MODELS=models, REF_TURBO=old, REF_TURBO_VIDEO=new, REF_TURBO_SOURCE=source,
                REF_TURBO_VIDEO_SOURCE=source, FFMPEG=Path(__file__), sh=lambda cmd, **kw: sh([str(a) for a in cmd], models),
                say=said.append, uv_exe=lambda: "uv", install_engine=lambda: None, licence=lambda **kw: None,
                build_fast_weights=lambda env=None: built.append("fast"), build_tts_q4=lambda: built.append("tts"),
                image_engine_ready=lambda: False, check=lambda *a, **k: True), \
                unittest.mock.patch.object(h3mac_audio, "build_ref_w8a8", lambda c: built.append("w8a8")):
            h3mac.setup(None)
        return models, said, built

    @staticmethod
    def adapter_tools(cmd, models):
        """The download and the converter of setup; like the real one, this converter refuses a folder with files in it."""
        if "download" in cmd and "lora" in cmd:
            (models / "comfy-loras").mkdir(exist_ok=True)
            (models / "comfy-loras" / "lora").write_bytes(b"lora")
        elif "--output-dir" in cmd:
            out = Path(cmd[cmd.index("--output-dir") + 1])
            if out.exists() and any(out.iterdir()):
                raise subprocess.CalledProcessError(2, "convert")
            write_adapter(out)

    def test_a_stopped_or_incomplete_adapter_conversion_is_done_again(self):
        def stopped(old, new):              # the converter was stopped before its manifest
            write_adapter(old)
            write_adapter(new)
            (new / "conversion_manifest.json").unlink()

        def missing(old, new):
            write_adapter(old)
            write_adapter(new)
            (new / "shards" / "1").unlink()

        def damaged(old, new):              # the right size, wrong bytes; the needed v0.1 this time
            write_adapter(old)
            write_adapter(new)
            (old / "shards" / "0").write_bytes(b"X" * 10)

        def leftover(old, new):             # stopped by a kill: the temporary folder is still there
            write_adapter(old)
            write_adapter(new.with_name("v1.0.tmp"))

        def a_file(old, new):               # a file, or a link to a folder, where a folder belongs
            write_adapter(old)
            new.write_text("x")
            new.with_name("v1.0.tmp").write_text("x")

        def a_link(old, new):
            write_adapter(old)
            write_adapter(old.with_name("elsewhere"))
            (old.with_name("elsewhere") / "shards" / "1").unlink()
            new.symlink_to(old.with_name("elsewhere"))
        for prepare in (stopped, missing, damaged, leftover, a_file, a_link):
            with self.subTest(prepare.__name__):
                models, said, built = self.setup_adapters(self.adapter_tools, prepare)
                self.assertTrue(all(h3mac.adapter_ready(models / v, hashes=True) for v in ("v0.1", "v1.0")), said)
                self.assertFalse((models / "v1.0.tmp").exists() or (models / "v0.1.tmp").exists())
                self.assertEqual(sum("已經轉好了" in s for s in said), 1, said)
                self.assertEqual(built, ["fast", "tts", "w8a8"])

    def test_an_adapter_with_missing_files_is_not_ready(self):
        with tempfile.TemporaryDirectory(prefix="h3mac-adapter-") as d:
            a = Path(d) / "a"
            self.assertFalse(h3mac.adapter_ready(a))
            write_adapter(a)
            self.assertTrue(h3mac.adapter_ready(a) and h3mac.adapter_ready(a, hashes=True))
            (a / "shards" / "1").write_bytes(b"X" * 10)
            self.assertTrue(h3mac.adapter_ready(a))                      # the quick check looks at names and sizes
            self.assertFalse(h3mac.adapter_ready(a, hashes=True))
            (a / "shards" / "1").write_bytes(b"1")
            self.assertFalse(h3mac.adapter_ready(a))
            write_adapter(a)
            (a / "adapter.safetensors.index.json").unlink()
            self.assertFalse(h3mac.adapter_ready(a))
            for index in ("", "{}", '{"weight_map": []}', '{"weight_map": {"w0": "shards/0"}}'):   # empty, or cut short
                write_adapter(a)
                (a / "adapter.safetensors.index.json").write_text(index)
                self.assertFalse(h3mac.adapter_ready(a, hashes=True))
            write_adapter(a)
            (a / "conversion_manifest.json").write_text("{}")
            self.assertFalse(h3mac.adapter_ready(a))

    def test_setup_goes_on_without_the_v1_reference_adapter(self):
        """v1.0 is optional (clips then take v0.1): its failed download must not stop the steps after it."""
        def offline(cmd, models):
            if "download" in cmd and "lora" in cmd:
                raise subprocess.CalledProcessError(1, "hf")

        def no_file(cmd, models):           # the download reports success, the file is not there
            pass
        with self.assertRaises(SystemExit) as stop:                     # v0.1 is needed
            self.setup_adapters(offline)
        self.assertEqual(str(stop.exception), "❌ 參考片段和配音要用的 v0.1 沒有裝好（下載或轉換失敗，原因在上面）：再跑一次 setup 會接著做")

        def damaged(cmd, models):
            self.adapter_tools(cmd, models)
            if "download" in cmd and "lora" in cmd:
                (models / "comfy-loras" / "lora").write_bytes(b"damaged")
        for sh in (offline, no_file, damaged):
            with self.subTest(sh.__name__):
                models, said, built = self.setup_adapters(sh, lambda old, new: write_adapter(old))
                self.assertFalse((models / "comfy-loras" / "lora").exists() or (models / "v1.0").exists())
                self.assertEqual(built, ["fast", "tts", "w8a8"])
                said = next(s for s in said if "v1.0 沒有裝好" in s)
                self.assertIn({"offline": "（下載或轉換失敗，原因在上面）", "no_file": "（No such file or directory）", "damaged": "（lora 的 sha256 不對，已刪掉）"}[sh.__name__], said)
                self.assertNotIn("Command", said)

    def test_setup_leaves_out_an_adapter_that_is_switched_off(self):
        said, asked = {}, {}
        for name, value in (("", ""), ("H3MAC_REF_TURBO", "v0.1"), ("H3MAC_PICTURE_TURBO", "0"), ("H3MAC_FAST_PATH", "0")):
            tried = asked[name] = []

            def sh(cmd, models):
                if "download" in cmd:
                    tried.append(cmd[cmd.index("download") + 2])
                self.adapter_tools(cmd, models)
            with self.subTest(name), unittest.mock.patch.dict(os.environ, {name: value} if name else {}):
                _, said[name], _ = self.setup_adapters(sh, lambda old, new: write_adapter(old))
        picture = h3mac.PICTURE_TURBO_SOURCE["file"]
        self.assertEqual([("lora" in asked[n], picture in asked[n]) for n in asked], [(True, True), (False, True), (True, False), (True, False)])
        self.assertIn("   v1.0 不準備：設了 H3MAC_REF_TURBO=v0.1", said["H3MAC_REF_TURBO"])
        self.assertIn(f"   {h3mac.PICTURE_TURBO} 不準備：設了 H3MAC_FAST_PATH=0", said["H3MAC_FAST_PATH"])


class Interrupt(unittest.TestCase):
    def test_sigterm_stops_the_engine_and_records_the_job(self):
        """An agent's tool timeout or a closed terminal sends SIGTERM: the engine must not keep running orphaned."""
        d = Path(tempfile.mkdtemp(prefix="h3mac-int-"))
        (d / "manifest.json").write_text(json.dumps({"jobs": [text_job()]}), encoding="utf-8")
        marker = f"301.{os.getpid():07}"   # its own: another suite may run at the same time
        driver = d / "driver.py"
        driver.write_text(f"""
import os, sys, argparse
os.environ["H3MAC_HOME"] = {str(d / "home")!r}
sys.path.insert(0, {str(ROOT / "h3-multimodal-colab" / "scripts")!r})
import h3mac
h3mac.check = lambda *a, **k: True
h3mac.engine_cmd = lambda plan, out, prof: ["sleep", "{marker}"]
h3mac.run(argparse.Namespace(manifest={str(d / "manifest.json")!r}, confirmed=False, force=False, profile="preview"))
""", encoding="utf-8")
        p = subprocess.Popen([sys.executable, str(driver)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        res = d / "out" / "results.json"
        for _ in range(100):
            if res.is_file() and "running" in res.read_text(encoding="utf-8"):
                break
            __import__("time").sleep(0.1)
        __import__("time").sleep(0.5)
        self.assertEqual(subprocess.run(["pgrep", "-f", f"sleep {marker}"], capture_output=True).returncode, 0)
        p.send_signal(__import__("signal").SIGTERM)
        p.wait(60)
        self.assertNotEqual(subprocess.run(["pgrep", "-f", f"sleep {marker}"], capture_output=True).returncode, 0,
                            "the engine is still running after SIGTERM")
        r = json.loads(res.read_text(encoding="utf-8"))["shot01"]
        self.assertEqual(r["status"], "error")
        self.assertIn("中斷", r["error"])
        import fcntl
        with open(d / "home" / "run.lock", "w") as lock:  # released: a new batch can start
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        shutil.rmtree(d)


class Wait(unittest.TestCase):
    def test_a_finished_engine_is_seen_at_once_not_at_the_next_poll(self):
        """A 6 s voice line must not cost 10 s: the job ends when the engine does, not at a 10 s progress tick."""
        import time
        d = Path(tempfile.mkdtemp())
        plan = h3mac.plan_job(text_job(), "preview")
        plan["profile_name"] = "preview"
        orig = h3mac.engine_cmd
        h3mac.engine_cmd = lambda plan, out, prof: ["sleep", "0.2"]
        try:
            t0 = time.time()
            res = h3mac.run_job(text_job(), plan, d, d, t0)
            self.assertLess(time.time() - t0, 3)
            small = h3mac.run_job(text_job(), dict(plan, small_start=(576, 320, 1)), d, d, time.time())
            told = h3mac.run_job(text_job(), dict(plan, picture_prompt="She smiles."), d, d, time.time())
        finally:
            h3mac.engine_cmd = orig
        self.assertEqual(res["status"], "error")  # no clip was written
        self.assertEqual((res["first_canvas"], small["first_canvas"]), ("864x480", "576x320"))
        self.assertEqual((res["first_canvas_forwards"], small["first_canvas_forwards"]), (0, 1))
        self.assertEqual((res.get("picture_prompt"), told["picture_prompt"]), (None, "She smiles."))
        shutil.rmtree(d)


class Logs(unittest.TestCase):
    def test_progress_and_peak_memory_are_read_from_the_engine_log(self):
        d = Path(tempfile.mkdtemp())
        log = d / "a.log"
        log.write_text("loading\n  step 3/8  151.0s  eta 12.6 min\n"
                       "        12345678912  peak memory footprint\n", encoding="utf-8")
        self.assertEqual(h3mac.last_status(log), "12345678912  peak memory footprint")
        log.write_text("loading\n  step 3/8  151.0s  eta 12.6 min\n", encoding="utf-8")
        self.assertEqual(h3mac.last_status(log), "step 3/8  151.0s  eta 12.6 min")
        log.write_text("x\n    15790000000  peak memory footprint\n", encoding="utf-8")
        self.assertEqual(h3mac.peak_memory_gb(log), 15.79)
        shutil.rmtree(d)


@unittest.skipUnless(h3mac.ffmpeg_exe(), "no ffmpeg on this machine")
class Media(unittest.TestCase):
    def test_decode_check_reads_streams_and_level(self):
        d = Path(tempfile.mkdtemp())
        f = d / "t.mp4"
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=24:duration=1",
                        "-f", "lavfi", "-i", "sine=frequency=440:duration=1:sample_rate=32000", "-ac", "2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(f)], check=True)
        info, err = h3mac.media_check(f)
        self.assertIsNone(err)
        self.assertEqual(info["decode_check"], "ok")
        self.assertIn("64x64", info["video"])
        self.assertIn("32000 Hz", info["audio"])
        self.assertGreater(info["audio_mean_db"], -40)
        f.write_bytes(f.read_bytes()[: len(f.read_bytes()) // 3])  # truncated file
        _, err = h3mac.media_check(f)
        self.assertTrue(err)
        shutil.rmtree(d)


    def test_a_picture_is_replaced_in_one_step(self):
        """A second run on the same manifest writes the same picture while the first one's engine may read it."""
        with tempfile.TemporaryDirectory(prefix="h3mac-pic-") as d:
            dst, bad = Path(d) / "a.png", Path(d) / "bad.jpg"
            bad.write_text("no picture")
            self.assertTrue(h3mac.write_picture(["-f", "lavfi", "-i", "testsrc=size=64x32", "-frames:v", "1"], dst))
            self.assertEqual(h3mac.image_size(dst), (64, 32))
            before = dst.read_bytes()
            held = open(dst, "rb")
            self.assertTrue(h3mac.write_picture(["-f", "lavfi", "-i", "color=red:size=96x32", "-frames:v", "1"], dst))
            self.assertEqual(held.read(), before)                       # an open reader keeps the whole old picture
            held.close()
            self.assertEqual(h3mac.image_size(dst), (96, 32))
            self.assertFalse(h3mac.write_picture(["-i", str(bad), "-frames:v", "1"], dst))
            self.assertEqual(h3mac.image_size(dst), (96, 32))
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["a.png", "bad.jpg"])


class FastPath(unittest.TestCase):
    def test_preview_text_480p_uses_the_fast_path(self):
        job = {"id": "f1", "type": "video", "mode": "text", "prompt": "a fox", "seconds": 5, "aspect": "16:9",
               "resolution": "480P", "seed": 43}
        orig = h3mac.fast_path_ready
        try:
            h3mac.fast_path_ready = lambda: True
            p = h3mac.plan_job(job, "preview", rng=random.Random(1))
            self.assertTrue(p.get("fast_path"), p)
            self.assertEqual(p["steps"], 3)
            cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
            for flag in ("--audio-extra-steps", "--w8a8-weights", "--lora-fused-qkv", "--dit-cache-mb"):
                self.assertIn(flag, cmd)
            self.assertEqual(cmd[cmd.index("--draft-resolution") + 1], "448x256")
            self.assertTrue(cmd[cmd.index("--turbo-lora") + 1].endswith(h3mac.FAST_LORA))
            q = h3mac.plan_job(dict(job, seconds=10), "preview", rng=random.Random(1))
            self.assertFalse(q.get("fast_path"))  # longer than measured: stays on the 4-NFE preview
            self.assertFalse(h3mac.plan_job(dict(job, seconds=5.4), "preview", rng=random.Random(1)).get("fast_path"))
            self.assertFalse(h3mac.plan_job(dict(job, aspect="1:1"), "preview", rng=random.Random(1)).get("fast_path"))
            tall = h3mac.plan_job(dict(job, aspect="9:16"), "preview", rng=random.Random(1))
            self.assertEqual((tall.get("fast_path"), tall["steps"], tall["width"], tall["height"]), (True, 3, 480, 864))
            tcmd = [str(c) for c in h3mac.engine_cmd(tall, Path("/x/o.mp4"), Path("/x/p.json"))]
            swap = {"864x480": "480x864", "448x256": "256x448"}  # the 16:9 command with both canvases turned
            self.assertEqual(tcmd, [swap.get(str(c), str(c)) for c in cmd])
            r = h3mac.plan_job(job, "quality", rng=random.Random(1))
            self.assertFalse(r.get("fast_path"))
            h3mac.fast_path_ready = lambda: False
            self.assertFalse(h3mac.plan_job(job, "preview", rng=random.Random(1)).get("fast_path"))
        finally:
            h3mac.fast_path_ready = orig

    def test_the_draft_follows_the_engine(self):
        """Both forwards on the full canvas with --draft-carry-noise, on an engine that knows it; on an older one the small draft
        it was measured with."""
        job = {"id": "f1", "type": "video", "mode": "text", "prompt": "a fox", "seconds": 5, "resolution": "480P", "seed": 43}
        orig, engine, home = h3mac.fast_path_ready, h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-draft-"))

        def command(knows, aspect):
            h3mac.ENGINE = self.engine_with(home, knows)
            plan = h3mac.plan_job(dict(job, aspect=aspect), "preview", rng=random.Random(1))
            return [str(c) for c in h3mac.engine_cmd(plan, Path("/x/o.mp4"), Path("/x/p.json"))]
        try:
            h3mac.fast_path_ready = lambda: True
            for aspect, new, old in (("16:9", "864x480", "448x256"), ("9:16", "480x864", "256x448")):
                with self.subTest(aspect=aspect):
                    before, after = command("", aspect), command("--draft-carry-noise", aspect)
                    i = before.index("--draft-resolution")
                    self.assertEqual(before[i : i + 4], ["--draft-resolution", old, "--draft-upsample", "bilinear"])
                    self.assertEqual(before[before.index("--turbo-lora-scale") + 1], "1.0")
                    before[before.index("--turbo-lora-scale") + 1] = h3mac.FAST_LORA_SCALE
                    self.assertEqual(after, before[:i] + ["--draft-resolution", new, "--draft-upsample", "dct",
                                                          "--draft-carry-noise"] + before[i + 4:])
        finally:
            h3mac.fast_path_ready, h3mac.ENGINE = orig, engine

    def test_four_forwards_start_on_a_smaller_canvas(self):
        """Clips of four forwards with a first or last picture: the first at 2/3 of the sides with an engine that has the
        learned change of size. Not from text, references or a recording, not eight forwards, not an engine without it."""
        engine, home = h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-small-"))
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=864x480:duration=1", "-frames:v", "1",
                        str(home / "pic.png")], check=True)
        first = dict(mode="frames", first="pic.png", prompt="The camera pushes in while the woman smiles.")
        both = dict(first, last="pic.png")
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:rate=24", "-f", "lavfi", "-i",
                        "sine=frequency=330:duration=5:sample_rate=48000", "-t", "5", "-pix_fmt", "yuv420p", str(home / "clip.mp4")], check=True)
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=5", str(home / "voice.wav")],
                       check=True)
        ref = dict(mode="ref", inputs=["pic.png"], prompt="@圖片1 waves.")
        style = dict(mode="ref", inputs=["clip.mp4"], prompt="A scene in the style of @影片1.", aspect="9:16")
        drive = dict(mode="ref", inputs=["pic.png"], drive_audio="voice.wav", prompt="@圖片1 says @音訊1.", aspect="9:16")
        extend = dict(mode="ref", extend="clip.mp4", prompt="The scene goes on.", aspect="auto")
        kinds = [  # (job, profile, canvas of the first forward)
            (first, "preview", "576x320"), (both, "preview", "576x320"), (dict(first, seconds=15), "preview", "576x320"),
            (dict(first, aspect="4:3"), "preview", "416x320"), (dict(first, aspect="1:1"), "preview", "320x320"),
            (dict(first, aspect="21:9"), "preview", "736x320"), (dict(first, resolution="720P"), "preview", "864x480"),
            (dict(first, resolution="720P", aspect="9:16"), "preview", "480x864"), (dict(both, first=None), "preview", "576x320"),
            (dict(seconds=3), "preview", None), (dict(seconds=12, aspect="9:16"), "preview", None), (dict(seconds=5), "preview", None),
            (ref, "preview", None), (style, "preview", None), (drive, "preview", None), (dict(drive, fast=False), "preview", None),
            (first, "quality", None), (dict(first, fast=False), "preview", None), (extend, "preview", None), (drive, "quality", None)]

        def made(job, profile, text):
            h3mac.ENGINE = self.engine_with(home, text)
            plan = h3mac.plan_job(text_job(**dict(dict(seconds=5), **job)), profile, rng=random.Random(1), base=home)
            return plan, [str(c) for c in h3mac.engine_cmd(plan, home / "o.mp4", home / "p.json")]
        old = f"{h3mac.CARRY_NOISE[-1]} {h3mac.SOUND_FIRST}"
        try:
            with unittest.mock.patch.object(h3mac, "fast_path_ready", lambda: True), \
                    unittest.mock.patch.object(h3mac, "ref_ready", lambda: True):
                for job, profile, canvas in kinds:
                    with self.subTest(job=job, profile=profile):
                        job = dict(dict(prompt=PROMPT), **job)
                        (before, stock), (plan, cmd) = made(job, profile, old), made(job, profile, old + ' "learned"')
                        extra = [] if canvas is None else ["--draft-resolution", canvas, "--draft-steps", "1", *h3mac.SMALL_START]
                        if extra:
                            i = cmd.index("--draft-resolution")
                            self.assertEqual(cmd[i : i + len(extra)], extra)
                            cmd[i : i + len(extra)] = []
                            self.assertLess(plan["estimate_s"], 0.95 * before["estimate_s"])
                            self.assertIn(f"4 次 DiT（前 1 次 {canvas}）", h3mac.forwards(plan))
                        else:
                            self.assertEqual(plan["estimate_s"], before["estimate_s"])
                        self.assertEqual(cmd, stock)
                        with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):
                            self.assertNotIn("--draft-steps", made(job, profile, old + ' "learned"')[1])
                        with unittest.mock.patch.dict(os.environ, H3MAC_SMALL_START="0"):
                            self.assertEqual(made(job, profile, old + ' "learned"')[1], stock)
                plan, _ = made(dict(drive, fast=False), "preview", old)
                self.assertEqual(plan["steps"], h3mac.PROFILES["quality"]["steps"])
                self.assertTrue(any("fast: false" in w for w in plan["warnings"]))
        finally:
            h3mac.ENGINE = engine
            shutil.rmtree(home, ignore_errors=True)

    def test_only_what_somebody_says_is_left_out_of_the_picture(self):
        """(the prompt, what is left of it for the picture or None, whether every quote was clearly spoken or clearly not)"""
        import h3mac_speech as S
        cases = [
            ('She turns and says in Mandarin Chinese, "怎么会这样。" Then she smiles.', "She turns and says in Mandarin Chinese. Then she smiles.", True),
            ("a voice, says, <d>[Mandarin] 你好。</d> She pauses, then continues: <d>[Mandarin] 再見。</d>\n\noverall_soundscape: rain", "a voice, says. She pauses, then continues.\n\noverall_soundscape: rain", True),
            ("老船長對著鏡頭說：「今天的魚很新鮮。」他笑了。", "老船長對著鏡頭說。他笑了。", True),
            ("她指著招牌說：「就是這裡。」", "她指著招牌說。", True),
            ('The man asks, "Are you ready?" and she nods.', "The man asks and she nods.", True),
            ('The host holds a card and says "Welcome back" and waves', None, False),
            ('A neon sign says "BAR"; the girl says "let us go!"', 'A neon sign says "BAR"; the girl says.', True),
            ('He says: “第一章。” The book is titled "Night".', 'He says. The book is titled "Night".', True),
            ("(S1) whispers, <d>[Mandarin] 嗯……\n你是誰？</d> [Shot 2] Rain.", "(S1) whispers. [Shot 2] Rain.", True),
            ('a wooden shop sign reading "老茶館" hangs above', None, True), ("木招牌，上面寫著「小山咖啡」四個字", None, True),
            ('a subtitle at the bottom says "怎么会这样"', None, False), ('a neon sign that says "OPEN"', None, True), ('the letter says "come home"', None, True),
            ("招牌上說：「全部半價」", None, True), ("字幕說：「三年後」", None, True), ("老闆知道「小山」這家店", None, True), ("他叫「阿明」，站在門口", None, True),
            ("<Subject 1> 's voice is calm", None, True), ("She walks in the rain.", None, True), ("<d>[English] Hi.</d>", None, True), ("", None, True),
            # written
            ("牆上寫道「禁止吸煙」", None, True), ("街道盡頭有一家店「老張牛肉麵」", None, True), ("紀念碑上寫著「永垂不朽」", None, True), ("小說「紅樓夢」放在桌上", None, False),
            ('She says goodbye and walks past a door marked "EXIT".', None, True), ('The sign above the old wooden door says "OPEN".', None, True),
            ('She speaks next to a 6" screen. A sign reads "EXIT" behind her.', None, True), ('Her mug says "BOSS" in red', None, True),
            ('The letter on the table says "come home"', None, False), ('A bottle with the word "GLOW" on it', None, True), ('On-screen text: "Sale"', None, True),
            ("老板说：“欢迎光临。”", "老板说。", True), ("他用英語說：「Hello.」", "他用英語說。", True),
            # spoken
            ('She screams, "Help!"', "She screams.", True), ("他大叫：「救命！」", "他大叫。", True), ("女孩：「你好。」", None, False), ('Man: "Hi there."', None, False),
            ('"Get out!" she shouts.', "she shouts.", True), ("「快跑！」他喊道。", "他喊道。", True), ('<Subject 1> (S1) says to <Subject 2>, "Go."', "<Subject 1> (S1) says to <Subject 2>.", True),
            ('She says to Dr. Wu, "Help."', "She says to Dr. Wu.", True), ('The girl in the red shirt says, "Hi."', None, False), ('Both characters say, "Cheers!"', None, False),
            ('He reads aloud, "Once upon a time."', "He reads aloud.", True), ('"Hello," she says, "how are you?"', "she says.", True), ('He reads: "Once."', None, False),
            ('A door opens. She says "come in" and smiles.', "A door opens. She says and smiles.", True), ('He says in a low, tired voice, "Go home."', "He says in a low, tired voice.", True),
            ('She says, <d>[English] one</d> <d>[English] two</d>', "She says.", True), ('She says <d>[English] wait</d> Then she runs. A sign reads "EXIT".', 'She says. Then she runs. A sign reads "EXIT".', True),
            ("She says, <d>[Mandarin] 走。</d>她跑了", "She says. 她跑了", True), ("她說：<d>[Mandarin] 走。</d>她跑了", "她說。她跑了", True),
            ('Aligned line.\n\n<d>[English] Hi.</d>', "Aligned line.\n\n", True), ('他唱「茉莉花」', None, False), ("他唱著：「好一朵。」", "他唱著。", True),
            ('Her line: "Go."', "Her line.", True), ('He holds the note "Go"', None, True), ("她輕聲問，「你是誰？」然後轉身。", "她輕聲問。然後轉身。", True),
        ]
        # what stays reads like a sentence
        cases += [
            ("當她說「我願意」時，他哭了。", "當她說時，他哭了。", True), ("她說<d>[Mandarin] 走</d>就跑了。", "她說就跑了。", True), ('(she says, "hi")', "(she says)", True),
            ("She says <d>[English] Go</d>/<d>[English] Now</d>.", "She says.", True), ('He says "go" — then runs.', "He says — then runs.", True),
            ('She says, "hi"\nand waves.', "She says.\nand waves.", True), ("[Shot 1] <d>[English] Hi.</d>\n[Shot 2] She runs.", "[Shot 1]\n[Shot 2] She runs.", True),
            ('A cake with "Happy Birthday!" She says, "Thank you."', 'A cake with "Happy Birthday!" She says.', False),
        ]
        for prompt, left, sure in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(S.without_speech(prompt), (left, sure))
        spoken = [
            'A young chef in a white uniform tastes the soup, looks up and says: "Perfect!"', 'An elderly man on a park bench turns to the camera and says in Cantonese, "食咗飯未呀？"',
            'Maria whispers, "Do not move."', "女主播對著鏡頭說：「歡迎來到直播間」", "旁白：「很久很久以前。」", "“快跑！”男孩大喊。", "老人看著窗外，低聲說：「下雨了。」",
            'She looks at the phone, laughs and says, "He finally wrote back."', 'The two friends hug. "I missed you," the taller one says.', 'Voice-over: "In a world of silence..."',
            "機器人說：「你好，我是小安。」", "女人轉頭問：「你聽到了嗎？」", 'He says, in the voice of @audio1, "I still draw."', 'She speaks the line of @audio1 calmly and warmly, "Every day."',
            "男人對著鏡頭開心地說出 @音訊1 的台詞：「回家吧。」", 'He turns the violin to the light, and says: "Listen."', '"Run!" the man yells.', "小男孩大喊「媽媽！」", 'He speaks in Mandarin Chinese "走"',
            'The kids say, "Thank you!"', 'The robot says, "Hello."', 'The chef says in Italian, "Buon appetito!"', '"Where are you?" asks the man on the phone.', '"Get down!" the soldier shouts.',
            'The mother of the boy says, "Dinner!"', 'The woman behind the counter says, "Next!"', 'The man in front of the camera says: "Follow me."', 'He says quietly but firmly, "Leave."',
            'She continues, "And it is free."', 'Emma says "It finally arrived!" and opens the box.', 'The young woman with red hair says "I am done."', "她拿起瓶子說：「這款真的很好用！」", "他對手機說：「喂？」", "男主角低聲道：「別動。」", "畫外音：「多年以後……」", "他用低沉的聲音說：「過來。」", "她害羞的笑著說：「好。」",
            'The man that sits by the fire says, "Come closer."', 'The woman steps back and the man says, "Wait."', '"Who are you?" asks the old man.', "她對他說：「我等你。」", "她轉身說：「走吧。」",
            "店裡的老闆說：「便宜賣你。」", "一個男人站在台上說：「大家好。」",
        ]
        written = [   # a sign, a product or a title that somebody speaks next to: never cut, whatever else is unclear
            'The neon sign above the bar says: "OPEN LATE"', 'His hat says: "COACH"', 'Her phone says: "1 new message"', 'The cake on the table says, "Happy Birthday, Tom!"',
            'The packaging says: "100% natural."', 'The jar on the shelf says: "COOKIES"', 'A woman speaks to the camera holding a "GLOW" bottle.', "店門口的燈箱說：「24小時營業！」",
            'The woman speaks warmly to the camera, a bottle of "GLOW" in her hand.', 'He sings under a "HAPPY BIRTHDAY" banner.', 'She adds a "SALE" sticker to the window.',
            'She whispers next to the "EXIT" sign.', 'He speaks in Tokyo under a red "RAMEN" lantern.', 'He tells her about the movie "Titanic".', 'She answers the door in a "NASA" hoodie.',
            'He walks into a bar called "The Whale" and says hello.', 'He says goodbye to the "TITANIC" crew.', 'A shop window with "Yes, we are open." The clerk says hello.', 'Graffiti: "NO WAR!" A man shouts.',
            'The dialogue box shows: "HELLO"', 'the lines on the wall: "REVOLT"', 'narration caption: "1945"', 'He says nothing at all: "SILENCE"', 'The flag on the ship says: "FREEDOM!"',
            "門上的牌子說「營業中」", "手機螢幕說「電量不足」", "包裝上說「純天然」", "公司理念「誠信」", "法律顧問「陳律師」", "圖說：「台北一〇一」", "他邊走邊說，「老茶館」的招牌在他身後亮著。", "漫畫對白：「砰」",
            "蛋糕上有「生日快樂！」", "畫面上方出現文字：「限時搶購」", "她介紹這款「水光精華」", "男人穿著印有「冠軍」的外套說話", "手機收到簡訊說：「我到了。」", "電視上說「颱風警報」",
            # a person right before the verb who is not the one that says it
            'The poster behind the man says "COMING SOON"', 'The T-shirt on the boy says "I LOVE NY"', 'The note from his mother says "Dinner is in the fridge."', 'The sign he holds says "FREE HUGS"',
            'The cardboard he holds up says, "Need a ride."', 'The sign next to the woman says: "CLOSED"', "他舉著的牌子說：「我們要加薪！」", "他的衣服上說「冠軍」", "她身後的霓虹燈說「酒吧」", "他看著牌子，上面說：「請勿進入！」",
            "他的蛋糕說「生日快樂」", "女孩手臂的刺青說：「永不放棄」", "店門口的人形立牌說「買一送一」", "蛋糕說「生日快樂」",
            'He walks past a truck that says "Fresh fish daily!"', 'The woman looks up at the wall, which says "No entry!"', 'She opens the letter, and it says: "You are hired."',
            'The chef apron says "Bon appetit!"', 'She walks in and the sign behind the man says "CLOSED"', 'The boy laughs, and the T-shirt on the girl says "I LOVE NY"',
            'She laughs while the poster beside the man says "No smoking!"', '"Welcome home!" says the banner he painted.', "他走出門，對面招牌說「營業中」", "她手機對話框說「在嗎？」",
            "轉角咖啡店說「歡迎光臨」", "他外套背後說「冠軍」", "女孩翻開卡片，裡面說：「生日快樂！」", "男人走近，車身說「宅急便」", "店員身後價目表說「珍奶50元」", "他拿起雜誌，封面說：「年度人物」", "她翻過卡片，正面說：「生日快樂！」",
            # something else happens before the colon, or the verb's object is written
            'She says goodbye, and the marquee lights up: "TONIGHT ONLY!"', 'He asks for help, then a popup appears: "Access denied."', 'He speaks under a banner: "Welcome home!"',
            'She adds "SALE" to the board.', 'He adds "Happy Birthday!" to the cake.', 'The teacher explains "Photosynthesis" to the class.', 'She adds "SALE" stickers to the window.', 'She sings "Moonlight" with the kids.', 'The host announces "Best Actor" and opens the envelope.',
            'Marquee says: "TONIGHT ONLY!"', 'Chalkboard says: "Today\'s special!"', 'The bottle turns and says: "Drink me."', 'The mannequin of a man in red says "Buy now!"', 'Lumen says, "GLOW"', 'She says "GLOW" bottles sell best.', 'The bottle in his hand turns and says: "Drink me."',
            'The tall lamp over the way glows and says: "Open!"', '"NO WAR!" The boy shouts.',
            'The tall neon sign over the entrance of the little noodle shop at the end of the wet and narrow street, and says: "Open!"',
        ]
        for prompt in spoken + written:
            with self.subTest(prompt=prompt):
                left, sure = S.without_speech(prompt)
                self.assertEqual(left is None, prompt in written, left)
                self.assertTrue(sure or prompt in written)
        long = "She " + "walks slowly through the quiet old house, " * 5 + 'looks up and says: "Hello."'
        self.assertTrue(long.startswith(S.without_speech(long)[0][:-1]))   # a sentence of more than 200 characters
        started = __import__("time").process_time()
        for run in (" ", "\t", ", ", '"', "a ", "says ", "she says a, ", "「", "and ", "the ", "他說"):   # a long run of anything is no trap
            for tail in ("b", '"b"'):
                S.without_speech("a" + run * 4000 + tail)
        self.assertLess(__import__("time").process_time() - started, 5)
        for prompt, want in (
                ("No subtitles, no captions, no logos and no readable text anywhere.", False), ("zero overlaid text, captions, or watermarks", False),
                ("The clip has no logo, watermark or subtitle.", False), ("Do not add captions.", False), ("不要字幕。", False), ("畫面乾淨，沒有字幕", False),
                ("無字幕", False), ("a subtitle-free picture", False), ("She walks in the rain.", False), ("<d>[English] I hate subtitles.</d>", False), ("", False),
                ("White Chinese subtitles at the bottom show each line.", True), ("畫面下方有白色字幕。", True), ("No logo. Burnt-in captions in English.", True),
                ("The film is subtitled in Japanese", True), ("No music, English subtitles at the bottom.", True), ("不要音樂，畫面下方有白色字幕。", True),
                ("特別大的白色字幕在下方", True), ("她不停地說話，下方有字幕", True), ("沒有配樂，但要有字幕", True), ("Without music but with English subtitles.", True),
                ("She doesn't move, yellow subtitles appear below", True), ("No logo, no watermark, subtitles", False), ("Avoid: watermark, logo, subtitles", False),
                ("Subtitles: none.", False), ("字幕：無", False), ("Subtitles are not allowed.", False), ("不要出現水印、字幕", False), ("The picture isn't covered by captions", False),
                ("Do not show any logos, watermarks, or English subtitles.", False), ("No logos, English captions, or black bars", False), ("Avoid text, large captions, logos", False),
                ("去除水印、中文字幕", False), ("禁止出現：水印、logo、中文字幕", False), ("不要logo，不要水印，字幕也不要", False), ("Remove all subtitles", False), ("Hide subtitles", False),
                ("Negative prompt: watermark, text, English subtitles", False), ("Do not add music, but show English subtitles.", True), ("請勿加音樂，要有中文字幕", True), ("Don't move the camera, English subtitles at the bottom.", True), ("請勿晃動鏡頭，下方白色字幕", True),
                ("No text or subtitles at the bottom.", False), ("No voice-over, large yellow captions show each word.", True),
                ("不要旁白，下方配英文字幕", True), ("She is not sad, and a caption reads her name", True)):
            with self.subTest(prompt=prompt):
                self.assertIs(S.subtitles_wanted(prompt), want)

    def test_a_preview_from_a_picture_runs_in_three_forwards(self):
        """With the converted FL2V LoRA and an engine that takes noise levels: that LoRA, --steps 4 and the levels, on every shape,
        for a first picture without a last one. Nothing else changes, and nothing at all without one of the two or with the switch off."""
        engine, home = h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-three-"))
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=864x480:duration=1", "-frames:v", "1",
                        str(home / "pic.png")], check=True)
        first = dict(mode="frames", first="pic.png", prompt=PROMPT)
        spoken = dict(first, prompt='She looks up and says, <d>[English] Not the "EXIT" sign!</d> A sign reads "EXIT".')
        kinds = [(first, "preview", True), (dict(first, last="pic.png"), "preview", False), (dict(first, first=None, last="pic.png"), "preview", False),
                 (dict(spoken, last="pic.png"), "preview", False), (dict(spoken, first=None, last="pic.png"), "preview", False),
                 (dict(first, last="pic.png", from_clip=True), "preview", False), (dict(first, seconds=5.5), "preview", True), (dict(first, seconds=6), "preview", False),
                 (dict(first, seconds=12), "preview", False), (dict(first, resolution="720P", aspect="9:16"), "preview", True),
                 (dict(prompt=PROMPT, seconds=12), "preview", False), (first, "quality", False), (dict(first, fast=False), "preview", False),
                 (dict(mode="ref", inputs=["pic.png"], prompt="@圖片1 waves."), "preview", False)]
        lora = str(h3mac.MODELS / h3mac.PICTURE_TURBO)

        def made(job, profile, text='"--draft-carry-noise" "--sound-lora" "learned" "--sigmas-video" "--sharpen" "--picture-prompt"', ready=True, **env):
            h3mac.ENGINE = self.engine_with(home, text)
            with unittest.mock.patch.dict(os.environ, env), \
                    unittest.mock.patch.object(h3mac, "adapter_ready", lambda folder, hashes=False: ready or Path(folder).name != h3mac.PICTURE_TURBO):
                plan = h3mac.plan_job(text_job(**dict(dict(seconds=5), **job)), profile, rng=random.Random(1), base=home)
                return plan, [str(x) for x in h3mac.engine_cmd(plan, home / "o.mp4", home / "p.json")]

        try:
            with unittest.mock.patch.object(h3mac, "fast_path_ready", lambda: True), unittest.mock.patch.object(h3mac, "ref_ready", lambda: True):
                for job, profile, three in kinds:
                    with self.subTest(job=job, profile=profile):
                        plan, cmd = made(job, profile)
                        old_plan, old = made(job, profile, H3MAC_PICTURE_TURBO="0")
                        self.assertEqual(old, made(job, profile, ready=False)[1])
                        if not three:
                            self.assertEqual((cmd, plan["estimate_s"]), (old, old_plan["estimate_s"]))
                            self.assertNotIn(lora, cmd)
                            continue
                        self.assertEqual((plan["steps"], old_plan["steps"]), (4, 5))
                        self.assertIn("3 次 DiT（前 1 次", h3mac.forwards(plan))
                        self.assertLess(plan["estimate_s"], 0.85 * old_plan["estimate_s"])
                        self.assertEqual(cmd[cmd.index("--turbo-lora") + 1], lora)
                        i = cmd.index("--sigmas-video")
                        self.assertEqual(cmd[i + 1 : i + 4], ["1,0.973,0.75", "--sharpen", "0.15"])
                        del cmd[i : i + 4]
                        cmd[cmd.index("--turbo-lora") + 1], cmd[cmd.index("--steps") + 1] = old[old.index("--turbo-lora") + 1], "5"
                        self.assertEqual(cmd, old)
                        self.assertIn("FL2V Turbo 4-step v1.3", h3mac.standard_weights([lora]))
                        self.assertNotIn("Turbo v4", h3mac.standard_weights(["--w8a8-weights", lora]))
                        self.assertNotIn("--sigmas-video", made(job, profile, '"--draft-carry-noise" "--sound-lora" "learned"')[1])
                        for engine_text in ('"--sigmas-video"', '"--sigmas-video" "--sharpen"'):   # it cannot leave the spoken words out
                            self.assertNotIn("--sigmas-video", made(job, profile, '"--draft-carry-noise" "--sound-lora" "learned" ' + engine_text)[1])
                        self.assertNotIn("--sigmas-video", made(job, profile, H3MAC_FAST_PATH="0")[1])
                for seconds, given in ((5.5, True), (5.6, False)):   # a longer picture makes letters up when it does not get the words
                    self.assertEqual(h3mac.picture_prompt("He says, <d>[English] Hi.</d>", seconds) is not None, given)
                plan, cmd = made(spoken, "preview")   # somebody speaks: the sound first, the picture without the words
                self.assertEqual(cmd[2], plan["prompt"])
                self.assertIn("Not the", cmd[2])
                i = cmd.index("--sound-lora")
                self.assertEqual(cmd[i : i + 4], ["--sound-lora", str(h3mac.MODELS / h3mac.TURBO_LORA), "--picture-prompt",
                                                  plan["prompt"].replace(', <d>[English] Not the "EXIT" sign!</d>', ".")])
                self.assertIn("聲音 4 次短的＋畫面 3 次 DiT（前 1 次", h3mac.forwards(plan))
                quiet_plan, quiet = made(first, "preview")
                self.assertEqual(cmd[3:i] + cmd[i + 4:], quiet[3:])
                more = plan["estimate_s"] - quiet_plan["estimate_s"]
                self.assertTrue(12 < more < 16, more)   # measured on the M6: 14.5 s
                self.assertIn("+ Turbo v4 step600 EMA (sound)", h3mac.clip_weights(plan, cmd))
                self.assertNotIn("(sound)", h3mac.clip_weights(quiet_plan, quiet))
                self.assertLess(plan["estimate_s"], made(spoken, "preview", H3MAC_PICTURE_TURBO="0")[0]["estimate_s"])
                for other in (dict(spoken, seconds=6), dict(spoken, fast=False)):
                    self.assertNotIn("--picture-prompt", made(other, "preview")[1])
                self.assertIn("--picture-prompt", made(dict(first, prompt="He says, <d>[Mandarin] 你好。</d>"), "preview")[1])
                # Text clips of the fast path have the sound first anyway: only the picture's prompt is new, and only with speech.
                text = dict(prompt=spoken["prompt"])
                plan, cmd = made(text, "preview")
                i = cmd.index("--picture-prompt")
                self.assertTrue(plan["fast_path"])
                self.assertEqual(cmd[i + 1], plan["prompt"].replace(', <d>[English] Not the "EXIT" sign!</d>', "."))
                self.assertIn("Not the", plan["prompt"])
                self.assertIn(h3mac.FAST_WEIGHTS, h3mac.clip_weights(plan, cmd))
                old_plan, old = made(text, "preview", '"--draft-carry-noise" "--sound-lora" "learned"')
                self.assertEqual((cmd[:i] + cmd[i + 2:], plan["estimate_s"]), (old, old_plan["estimate_s"]))
                self.assertNotIn("--picture-prompt", made(dict(prompt=PROMPT), "preview")[1])
                for longer in (6, 10, 12):
                    self.assertNotIn("--picture-prompt", made(dict(text, seconds=longer), "preview")[1])
                # Subtitles are wanted: the picture gets the words, and from a picture the four forwards that write them well.
                wants = dict(spoken, prompt=spoken["prompt"] + " English subtitles at the bottom.")
                self.assertNotIn("--picture-prompt", made(dict(prompt=wants["prompt"]), "preview")[1])
                (plan, cmd), (old_plan, old) = made(wants, "preview"), made(wants, "preview", H3MAC_PICTURE_TURBO="0")
                self.assertEqual((cmd, plan["estimate_s"]), (old, old_plan["estimate_s"]))
                # Nobody can tell whether this is spoken: four forwards as well.
                unclear = dict(first, prompt='Man: "Hi there."')
                (plan, cmd), (old_plan, old) = made(unclear, "preview"), made(unclear, "preview", H3MAC_PICTURE_TURBO="0")
                self.assertEqual((cmd, plan["estimate_s"]), (old, old_plan["estimate_s"]))
                quiet = dict(first, prompt=PROMPT + " English subtitles at the bottom.")   # nobody speaks: nothing to write down
                self.assertIn("--sigmas-video", made(quiet, "preview")[1])
                for said, much in ((True, "0.3"), (False, "0.15")):   # a picture that is the last frame of an earlier clip
                    cmd = made(dict(first, from_clip=said), "preview")[1]
                    self.assertEqual(cmd[cmd.index("--sharpen") + 1], much)
                self.assertEqual(made(dict(first, from_clip=True, seconds=6), "preview")[1], made(dict(first, seconds=6), "preview")[1])
                for wrong in (dict(first, from_clip="yes"), dict(first, from_clip=1), dict(from_clip="yes"), dict(first, first="@later", from_clip=0)):
                    self.assertIn("from_clip", h3mac.plan_job(text_job(seconds=5, **wrong), "preview", base=home, batch_ids=("later",))["skip"])
        finally:
            h3mac.ENGINE = engine
            shutil.rmtree(home, ignore_errors=True)

    def test_a_last_picture_takes_four_forwards(self):
        """In three a waving hand turned orange-red. The plan, its time and the time of a clip that still waits for its picture agree."""
        home = Path(tempfile.mkdtemp(prefix="h3mac-last-"))
        (home / "out").mkdir()
        everything = unittest.mock.patch.multiple(h3mac, engine_knows=lambda flags: True, int8_ready=lambda: True,
                                                  adapter_ready=lambda *a, **k: True)
        try:
            with everything:
                for pictures, last, three in ((1, False, True), (1, True, False), (2, True, False)):
                    self.assertEqual(h3mac.picture_turbo(5, pictures, 5, PROMPT, last), three)
                for prompt in (PROMPT, "She waves. <d>[English] We open at nine.</d>"):
                    seconds = {}
                    for anchors, steps in ((("first",), 4), (("first", "last"), 5), (("last",), 5)):
                        with self.subTest(prompt=prompt, anchors=anchors):
                            job = text_job(mode="frames", seconds=5, prompt=prompt, **dict.fromkeys(anchors, "@pic"))
                            (home / "out" / "pic.png").unlink(missing_ok=True)
                            waiting = h3mac.plan_job(job, "preview", base=home, batch_ids=("pic",))
                            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=864x480:duration=1",
                                            "-frames:v", "1", str(home / "out" / "pic.png")], check=True)
                            plan = h3mac.plan_job(job, "preview", base=home, batch_ids=("pic",))
                            self.assertTrue(waiting["deferred"])
                            self.assertEqual((plan["steps"], bool(plan.get("picture_turbo"))), (steps, steps == 4))
                            self.assertEqual(waiting["estimate_s"], plan["estimate_s"])
                            seconds[anchors] = plan["estimate_s"]
                    self.assertGreater(min(seconds["first", "last"], seconds["last",]), seconds["first",] + 15)
        finally:
            shutil.rmtree(home, ignore_errors=True)

    def test_a_job_can_ask_for_the_quicker_recipe(self):
        """"quick": true gives the fast path as it was before the sound came first and the draft filled the canvas, in the plan, the
        command, the time and results.json. Where that was never measured it changes nothing but a warning."""
        engine, home = h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-quick-"))
        spoken = 'She looks up and says, <d>[English] The storm is over.</d>'

        def made(job, profile="preview", text='"--draft-carry-noise" "--sound-lora" "learned" "--picture-prompt"'):
            h3mac.ENGINE = self.engine_with(home, text)
            plan = h3mac.plan_job(text_job(**dict(dict(seconds=5, prompt=spoken), **job)), profile, rng=random.Random(1), base=home)
            return plan, [str(x) for x in h3mac.engine_cmd(plan, home / "o.mp4", home / "p.json")]
        try:
            with unittest.mock.patch.object(h3mac, "fast_path_ready", lambda: True):
                for aspect, draft in (("16:9", "448x256"), ("9:16", "256x448")):
                    with self.subTest(aspect=aspect):
                        plan, cmd = made(dict(quick=True, aspect=aspect))
                        self.assertEqual(plan["warnings"], made(dict(aspect=aspect))[0]["warnings"])
                        for a in (["--draft-resolution", draft, "--draft-upsample", "bilinear"], ["--turbo-lora-scale", "1.0"], ["--steps", "3"],
                                  ["--audio-extra-steps", "1", "--audio-extra-context", "none"]):
                            self.assertEqual(cmd[cmd.index(a[0]):][:len(a)], a)
                        for flag in ("--sound-lora", "--picture-prompt", "--draft-carry-noise"):
                            self.assertNotIn(flag, cmd)
                        self.assertEqual(cmd, made(dict(aspect=aspect, quick=True), text='"--sound-lora"')[1])
                        self.assertEqual(h3mac.forwards(plan), f"2 次 DiT（前 1 次 {draft}）")
                        # engine, median of three, M6 24 GB: 84.5 s, and 131.8 without it
                        self.assertAlmostEqual(plan["estimate_s"], 84.5 + h3mac.RUNNER_S, delta=0.05 * 84.5)
                for job, profile in ((dict(seconds=10), "preview"), (dict(aspect="1:1"), "preview"), (dict(resolution="720P"), "preview"), ({}, "quality")):
                    with self.subTest(job=job, profile=profile):
                        plan, cmd = made(dict(job, quick=True), profile)
                        same, want = made(job, profile)
                        self.assertEqual((cmd, plan["estimate_s"]), (want, same["estimate_s"]))
                        self.assertEqual([w for w in plan["warnings"] if w not in same["warnings"]],
                                         [h3mac.QUICK_ONLY])
                self.assertEqual(made(dict(quick=False)), made({}))
                self.assertIn("setup", " ".join(made(dict(quick=True, fast=False))[0]["warnings"]))
                for wrong in (dict(quick="yes"), dict(quick=1, drive_audio="voice.wav")):
                    self.assertIn("quick", h3mac.plan_job(text_job(**wrong), "preview")["skip"])
            with unittest.mock.patch.object(h3mac, "fast_path_ready", lambda: False):   # the right size, but no weights: another reason
                said = made(dict(quick=True))[0]["warnings"]
                self.assertTrue([w for w in said if "setup" in w] and h3mac.QUICK_ONLY not in said, said)
        finally:
            h3mac.ENGINE = engine
            shutil.rmtree(home, ignore_errors=True)

    def test_which_clips_take_the_fast_path(self):
        """With an engine that makes the sound first: text at 480P and 720P from 5 to 10 s, any shape. With an older one: 5 s of text
        at 480P. Never a clip from a picture: two steps draw another face than the picture's."""
        orig, engine, home = h3mac.fast_path_ready, h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-kinds-"))
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=864x480:duration=1", "-frames:v", "1",
                        str(home / "pic.png")], check=True)
        first, last = dict(mode="frames", first="pic.png"), dict(mode="frames", last="pic.png")
        carry, sound = h3mac.CARRY_NOISE[-1], h3mac.SOUND_FIRST
        kinds = [  # (job, an engine without --sound-lora, one that makes the sound first)
            (dict(), True, True), (dict(aspect="9:16"), True, True), (dict(aspect="1:1"), False, True),
            (dict(aspect="4:3"), False, True), (dict(aspect="21:9", seconds=10), False, True),
            (dict(resolution="720P", aspect="3:4"), False, True),
            (dict(seconds=3), False, False), (dict(seconds=8), False, True), (dict(seconds=10), False, True),
            (dict(seconds=12), False, False), (dict(seconds=15), False, False),
            (dict(resolution="720P"), False, True), (dict(resolution="720P", aspect="9:16"), False, True),
            (dict(resolution="720P", seconds=10), False, True), (dict(resolution="720P", seconds=12), False, False),
            (first, False, False), (dict(first, last="pic.png", aspect="9:16"), False, False), (last, False, False),
            (dict(first, resolution="720P"), False, False), (dict(first, seconds=10), False, False)]
        try:
            h3mac.fast_path_ready = lambda: True
            for n, text in ((0, ""), (0, carry), (1, f"{carry} {sound}")):
                h3mac.ENGINE = self.engine_with(home, text)
                for kw, *want in kinds:
                    with self.subTest(engine=text, **kw):
                        plan = h3mac.plan_job(text_job(**kw), "preview", rng=random.Random(1), base=home)
                        self.assertNotIn("skip", plan, plan.get("skip"))
                        self.assertEqual(plan.get("fast_path", False), want[n])
                        self.assertFalse(h3mac.plan_job(text_job(**kw), "quality", rng=random.Random(1), base=home).get("fast_path"))
        finally:
            h3mac.fast_path_ready, h3mac.ENGINE = orig, engine
            shutil.rmtree(home, ignore_errors=True)

    def test_plan_names_the_recipe(self):
        """quick and the picture's own prompt, only where the plan has them."""
        say = 'A woman says: <d>[English] Hello.</d>'
        jobs = [text_job(id="usual", prompt=say), text_job(id="quick", prompt=say, quick=True), text_job(id="slow", fast=False)]
        with unittest.mock.patch.multiple(h3mac, fast_path_ready=lambda: True, engine_knows=lambda flags: True), \
                tempfile.TemporaryDirectory() as d:
            (Path(d) / "manifest.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                h3mac.plan_report(unittest.mock.Mock(manifest=str(Path(d) / "manifest.json"), profile="preview"))
        usual, quick, slow = json.loads(out.getvalue())["jobs"]
        self.assertEqual([r.get("quick") for r in (usual, quick, slow)], [False, True, None])
        self.assertNotIn("Hello", usual["picture_prompt"])
        self.assertNotIn("picture_prompt", quick)
        self.assertNotIn("picture_prompt", slow)

    def test_a_switch_that_does_nothing_is_said(self):
        """quick and from_clip on a voice line, a picture or a clip without a first picture: a warning, the plan stays the same."""
        voice = dict(id="v", type="tts", prompt="[Shot 1] <Subject 1> (S1) says, <d>[English] Hello there.</d>", seed=1)
        picture = dict(id="p", type="image", prompt="a cat", seed=1)
        with unittest.mock.patch.multiple(h3mac, ref_ready=lambda: True, image_ready=lambda: True):
            for job, field, says in ((voice, "quick", "quick 只對影片有作用"), (voice, "from_clip", "from_clip 只對影片有作用"),
                                     (picture, "quick", "quick 只對影片有作用"), (text_job(), "from_clip", "from_clip: true 只用在有首格")):
                with self.subTest(field, type=job["type"]), tempfile.TemporaryDirectory() as d:
                    plain, asked = (h3mac.plan_job(j, "preview", base=d) for j in (job, dict(job, **{field: True})))
                    self.assertEqual(len(asked["warnings"]), len(plain["warnings"]) + 1)
                    self.assertIn(says, asked["warnings"][-1])
                    self.assertEqual(dict(asked, warnings=0), dict(plain, warnings=0))
                    self.assertEqual(h3mac.plan_job(dict(job, **{field: False}), "preview", base=d), plain)
        first = dict(text_job(), mode="frames", first="a.png", from_clip=True)
        self.assertEqual(h3mac.no_effect(first), [])
        self.assertEqual(len(h3mac.no_effect(dict(text_job(), mode="frames", last="a.png", from_clip=True))), 1)

    def test_the_sound_comes_first_with_the_4_step_adapter(self):
        """The two-step adapter draws the picture, the 4-step one makes the sound; an engine that cannot do that keeps the
        extra forward for the sound. Never both, and never on a clip off the fast path."""
        orig, engine, home = h3mac.fast_path_ready, h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-sound-"))
        turbo, two = str(h3mac.MODELS / h3mac.TURBO_LORA), str(h3mac.MODELS / h3mac.FAST_LORA)
        try:
            h3mac.fast_path_ready = lambda: True
            limit = " ".join(h3mac.LOUDNESS_MAX_GAIN)
            for text in ("", h3mac.CARRY_NOISE[-1], f"{h3mac.CARRY_NOISE[-1]} {h3mac.SOUND_FIRST}",
                         f"{h3mac.CARRY_NOISE[-1]} {h3mac.SOUND_FIRST} {limit}"):
                h3mac.ENGINE = self.engine_with(home, text)
                for profile, fast in (("preview", True), ("quality", False)):
                    with self.subTest(engine=text, profile=profile):
                        plan = h3mac.plan_job(text_job(), profile, rng=random.Random(1), base=home)
                        cmd = [str(c) for c in h3mac.engine_cmd(plan, home / "o.mp4", home / "p.json")]
                        first = fast and h3mac.SOUND_FIRST in text
                        self.assertEqual(cmd[cmd.index("--turbo-lora") + 1], two if fast else turbo)
                        self.assertEqual(cmd.count(h3mac.SOUND_FIRST), int(first))
                        self.assertEqual(cmd.count("--audio-extra-steps"), int(fast and not first))
                        if first:
                            self.assertEqual(cmd[cmd.index(h3mac.SOUND_FIRST) + 1], turbo)
                        # one loudness, and the 4-step adapter's sound gets at most 20 dB of gain, on either route
                        self.assertEqual(cmd.count(h3mac.LOUDNESS[0]), int(fast or limit in text))
                        self.assertEqual(cmd.count(h3mac.LOUDNESS_MAX_GAIN[0]), int(limit in text))
        finally:
            h3mac.fast_path_ready, h3mac.ENGINE = orig, engine
            shutil.rmtree(home, ignore_errors=True)

    def test_a_long_or_large_clip_gets_the_large_buffer_cache_on_a_big_mac(self):
        """Above DIT_CACHE_MAX_ROWS, on a Mac with 128 GB or more: 32 GB of buffers under a 64 GB limit, on both routes; the
        small clips and the small Macs keep what they had, and so does H3MAC_FAST_PATH=0."""
        orig, engine, home, memory = h3mac.fast_path_ready, h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-cache-")), h3mac.total_memory_gb
        try:
            h3mac.fast_path_ready = lambda: True
            h3mac.ENGINE = self.engine_with(home, f"{h3mac.CARRY_NOISE[-1]} {h3mac.SOUND_FIRST}")
            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=864x480:duration=1", "-frames:v", "1",
                            str(home / "pic.png")], check=True)

            def memory_switches(total, profile="preview", **kw):
                h3mac.total_memory_gb = lambda: total
                cmd = h3mac.engine_cmd(h3mac.plan_job(text_job(**kw), profile, rng=random.Random(1), base=home), home / "o", home / "p")
                self.assertLessEqual(cmd.count("--dit-cache-mb"), 1)
                self.assertEqual(cmd.count("--memory-limit-gb"), 1)
                return (cmd[cmd.index("--memory-limit-gb") + 1], cmd[cmd.index("--dit-cache-mb") + 1] if "--dit-cache-mb" in cmd else None)
            for profile in ("preview", "quality"):
                for kw in (dict(seconds=10), dict(resolution="720P")):
                    with self.subTest(profile=profile, **kw):
                        self.assertEqual(memory_switches(256, profile, **kw), ("64", "32768"))
                        self.assertEqual(memory_switches(128, profile, **kw), ("64", "32768"))
                        for total in (96, 24, None):
                            self.assertEqual(memory_switches(total, profile, **kw), ("16", None))
                        with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):
                            self.assertEqual(memory_switches(256, profile, **kw), ("16", None))
                self.assertEqual(memory_switches(256, profile), memory_switches(24, profile))
                picture = dict(mode="frames", first="pic.png")           # its vision rows do not count: 5 s at 480P stay below
                self.assertEqual(memory_switches(256, profile, **picture), memory_switches(24, profile, **picture))
        finally:
            h3mac.fast_path_ready, h3mac.ENGINE, h3mac.total_memory_gb = orig, engine, memory
            shutil.rmtree(home, ignore_errors=True)

    def test_a_long_720p_clip_warns_on_a_small_mac_only(self):
        """720P above 5 s on the fast path: 10 s takes 18.9 of a small Mac's 24 GB."""
        orig, engine, home, memory = h3mac.fast_path_ready, h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-long-")), h3mac.total_memory_gb
        try:
            h3mac.fast_path_ready = lambda: True
            h3mac.ENGINE = self.engine_with(home, f"{h3mac.CARRY_NOISE[-1]} {h3mac.SOUND_FIRST}")
            for total, kw, warned in ((24, dict(resolution="720P", seconds=10), True), (24, dict(resolution="720P"), False),
                                      (24, dict(seconds=10), False), (256, dict(resolution="720P", seconds=10), False)):
                with self.subTest(total=total, **kw):
                    h3mac.total_memory_gb = lambda: total
                    plan = h3mac.plan_job(text_job(**kw), "preview", rng=random.Random(1), base=home)
                    self.assertTrue(plan["fast_path"])
                    self.assertEqual(any("記憶體峰值 18.9 GB" in w for w in plan["warnings"]), warned)
        finally:
            h3mac.fast_path_ready, h3mac.ENGINE, h3mac.total_memory_gb = orig, engine, memory
            shutil.rmtree(home, ignore_errors=True)

    def test_a_clip_that_waits_for_its_first_picture_is_estimated_like_the_finished_plan(self):
        orig, engine, home = h3mac.fast_path_ready, h3mac.ENGINE, Path(tempfile.mkdtemp(prefix="h3mac-waits-"))
        lora = unittest.mock.patch.object(h3mac, "adapter_ready", lambda folder, hashes=False: True)   # else a spoken line would change nothing
        lora.start()
        self.addCleanup(lora.stop)
        ready = h3mac.int8_ready
        try:
            h3mac.fast_path_ready = h3mac.int8_ready = lambda: True
            h3mac.ENGINE = self.engine_with(home, " ".join([h3mac.CARRY_NOISE[-1], h3mac.SOUND_FIRST, h3mac.PICTURE_PROMPT, *h3mac.PICTURE_SWITCHES[::2]]))
            for profile, kw in (("preview", dict(first="@pic")), ("preview", dict(first="@pic", last="@pic")), ("preview", dict(last="@pic")),
                                ("quality", dict(first="@pic")), ("preview", dict(first="@pic", resolution="720P")),
                                ("preview", dict(first="@pic", prompt="She says, <d>[English] Hello there.</d>")),
                                ("preview", dict(first="@pic", prompt='Unclear: "Hello there."')), ("preview", dict(first="@pic", fast=False))):
                job = text_job(mode="frames", seconds=5, **kw)
                shutil.rmtree(home / "out", ignore_errors=True)
                waits = h3mac.plan_job(job, profile, rng=random.Random(1), base=home, batch_ids=["pic"])
                self.assertTrue(waits.get("deferred"), waits.get("skip"))
                (home / "out").mkdir()
                subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={waits['width']}x{waits['height']}:duration=1",
                                "-frames:v", "1", str(home / "out" / "pic.png")], check=True)
                plan = h3mac.plan_job(job, profile, rng=random.Random(1), base=home, batch_ids=["pic"])
                with self.subTest(profile=profile, **kw):
                    self.assertFalse(plan.get("fast_path"))
                    self.assertAlmostEqual(waits["estimate_s"], plan["estimate_s"], delta=1)
        finally:
            h3mac.fast_path_ready, h3mac.ENGINE, h3mac.int8_ready = orig, engine, ready
            shutil.rmtree(home, ignore_errors=True)

    def shape_folder(self):
        """An engine with the fast path and everything that makes pictures, in a folder with a.png (480x640)."""
        home = Path(tempfile.mkdtemp(prefix="h3mac-shape-"))
        self.addCleanup(shutil.rmtree, home, ignore_errors=True)
        self.addCleanup(h3mac.RUN_STATE.update, pending=set(), failed=set(), sizes={})
        for name, value in (("fast_path_ready", lambda: True), ("int8_ready", lambda: True), ("image_ready", lambda: True),
                            ("ENGINE", self.engine_with(home, f"{h3mac.CARRY_NOISE[-1]} {h3mac.SOUND_FIRST}"))):
            patch = unittest.mock.patch.object(h3mac, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        (home / "out").mkdir()
        self.draw(home / "a.png", 480, 640)
        return home

    @staticmethod
    def draw(path, width, height):
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={width}x{height}:duration=1",
                        "-frames:v", "1", str(path)], check=True)

    def test_a_waiting_clip_is_estimated_in_the_shape_of_its_picture(self):
        home = self.shape_folder()
        ids = ["before", "pic"]
        for kw, size in ((dict(aspect="1:1"), (480, 480)), (dict(aspect="3:4", size="1K"), (480, 640)),
                         (dict(aspect="21:9"), (1152, 480)), (dict(aspect="auto"), (480, 480)),
                         (dict(aspect="auto", inputs=["a.png"]), (480, 640)),       # an edit has the shape of its input
                         (dict(aspect="auto", inputs=["@before"]), (864, 480))):    # not made yet: its shape is not known
            image = {"id": "pic", "type": "image", "prompt": "@圖片1 at dusk" if "inputs" in kw else "a lamp at dusk", **kw}
            h3mac.RUN_STATE.update(pending=set(ids), sizes={})
            h3mac.note_picture_size(image, h3mac.plan_job(image, "preview", rng=random.Random(1), base=home, batch_ids=ids))
            job = text_job(mode="frames", seconds=5, first="@pic", aspect="auto")
            waits = h3mac.plan_job(job, "preview", rng=random.Random(1), base=home, batch_ids=ids)
            self.draw(home / "out/pic.png", *h3mac.RUN_STATE["sizes"].get("pic", (1280, 720)))
            h3mac.RUN_STATE["pending"] = set()
            plan = h3mac.plan_job(job, "preview", rng=random.Random(1), base=home, batch_ids=ids)
            with self.subTest(**kw):
                self.assertTrue(waits.get("deferred"), waits.get("skip"))
                self.assertEqual([(p["width"], p["height"]) for p in (waits, plan)], [size] * 2)
                self.assertAlmostEqual(waits["estimate_s"], plan["estimate_s"], delta=1)

    def test_plan_shows_the_shape_that_run_takes(self):
        """A clip that starts from a picture of the same batch: `plan` and `run` have the same canvas, time and skip reasons."""
        class Planned(Exception):
            pass
        home, got = self.shape_folder(), {}
        args = mock.Mock(manifest=str(home / "manifest.json"), profile="preview", force=False, confirmed=False)
        for aspect, resolution, size in (("9:16", "480P", (480, 864)), ("1:1", "480P", (480, 480)), ("21:9", "480P", (1152, 480)),
                                         ("21:9", "720P", None)):    # over the canvas limit
            jobs = [{"id": "pic", "type": "image", "prompt": "a lamp at dusk", "aspect": aspect, "seed": 1},
                    text_job(id="clip", mode="frames", first="@pic", aspect="auto", resolution=resolution)]
            (home / "manifest.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                h3mac.plan_report(args)
            planned = json.loads(out.getvalue())["jobs"][1]
            self.assertEqual(h3mac.RUN_STATE["sizes"], {})
            with mock.patch.object(h3mac, "spec_summary", lambda m, plans, profile: got.update(plans) or (_ for _ in ()).throw(Planned)), \
                    self.assertRaises(Planned):
                h3mac.run(args)
            with self.subTest(aspect=aspect, resolution=resolution):
                self.assertEqual("skip" in planned, size is None)
                if size:
                    self.assertEqual((planned["width"], planned["height"]), size)
                for key in ("width", "height", "frames", "estimate_s", "skip"):
                    self.assertEqual(planned.get(key), got["clip"].get(key), key)

    def test_a_clip_that_waits_for_its_last_picture_has_the_shape_of_the_first(self):
        home = self.shape_folder()
        self.draw(home / "out/done.png", 640, 640)
        for first, size in (("a.png", (480, 640)), ("@done", (480, 480))):
            for batch in (["pic"], ["done", "pic"]):   # @done: of an earlier run, or finished in this one
                h3mac.RUN_STATE.update(pending={"pic"}, sizes={"pic": (1280, 720), "done": (640, 640)})
                job = text_job(mode="frames", seconds=5, first=first, last="@pic", aspect="auto")
                waits = h3mac.plan_job(job, "preview", rng=random.Random(1), base=home, batch_ids=batch)
                with self.subTest(first=first, batch=batch):
                    self.assertTrue(waits.get("deferred"), waits.get("skip"))
                    self.assertEqual((waits["width"], waits["height"]), size)

    def test_a_photo_taken_upright_is_not_estimated_on_its_side(self):
        home = self.shape_folder()
        self.draw(home / "b.jpg", 640, 480)
        plain = (home / "b.jpg").read_bytes()   # EXIF orientation 6: stored on its side, shown 480x640
        exif = b"Exif\0\0MM\0*" + struct.pack(">IHHHIHHI", 8, 1, 0x0112, 3, 1, 6, 0, 0)
        (home / "b.jpg").write_bytes(plain[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + plain[2:])
        h3mac.RUN_STATE.update(pending={"pic"}, sizes={"pic": (1280, 720)})
        job = text_job(mode="frames", seconds=5, first="b.jpg", last="@pic", aspect="auto")
        waits = h3mac.plan_job(job, "preview", rng=random.Random(1), base=home, batch_ids=["pic"])
        self.assertEqual((waits["width"], waits["height"]), (480, 640))
        self.draw(home / "out/pic.png", 1280, 720)
        h3mac.RUN_STATE["pending"] = set()
        plan = h3mac.plan_job(job, "preview", rng=random.Random(1), base=home, batch_ids=["pic"])
        self.assertEqual((plan["width"], plan["height"]), (480, 640))

    def test_a_picture_too_wide_for_720p_stops_the_clip_before_it_is_made(self):
        home = self.shape_folder()
        h3mac.RUN_STATE.update(pending={"pic"}, sizes={"pic": (2048, 864)})
        for resolution, refused in (("480P", False), ("720P", True)):
            job = text_job(mode="frames", seconds=5, first="@pic", aspect="auto", resolution=resolution)
            plan = h3mac.plan_job(job, "preview", rng=random.Random(1), base=home, batch_ids=["pic"])
            self.assertEqual("超過 H3 的畫布上限" in plan.get("skip", ""), refused, plan)

    def the_table_and_the_plans_agree(self):
        home = self.shape_folder()
        table, lengths = h3mac.seconds_table(), list(h3mac.SECONDS_TABLE_LENGTHS)
        self.assertEqual({p: {r: set(a) for r, a in rows.items()} for p, rows in table.items()},
                         {p: {"480P": set(h3mac.G.ASPECTS), "720P": set(h3mac.G.ASPECTS) - {"21:9"}} for p in ("preview", "quality")})
        for profile, resolution, aspect, seconds, kw in (
                ("preview", "480P", "16:9", 5, {}), ("preview", "480P", "21:9", 8, {}), ("preview", "720P", "4:3", 10, {}),
                ("preview", "480P", "16:9", 4, {}), ("preview", "480P", "16:9", 11, {}), ("quality", "480P", "1:1", 5, {}),
                ("preview", "480P", "9:16", 5, dict(first="a.png")), ("preview", "720P", "3:4", 6, dict(first="a.png", last="a.png")),
                ("quality", "720P", "16:9", 15, dict(last="a.png"))):
            job = text_job(aspect=aspect, resolution=resolution, seconds=seconds, mode="frames" if kw else "text", **kw)
            plan = h3mac.plan_job(job, profile, rng=random.Random(1), base=home)
            name = ("text", "first", "first_last")[len(kw)]
            with self.subTest(profile=profile, resolution=resolution, aspect=aspect, seconds=seconds, kind=name):
                self.assertEqual(table[profile][resolution][aspect][name][lengths.index(seconds)], round(plan["estimate_s"]))

    def test_the_line_that_announces_a_clip_counts_its_forwards(self):
        with unittest.mock.patch.object(h3mac, "engine_knows", lambda flags: True):
            self.assertEqual(h3mac.forwards({"steps": 3, "fast_path": True}), "聲音 4 次短的＋畫面 2 次 DiT")
            self.assertEqual(h3mac.forwards({"steps": 5}), "4 次 DiT")
        with unittest.mock.patch.object(h3mac, "engine_knows", lambda flags: False):
            self.assertEqual(h3mac.forwards({"steps": 3, "fast_path": True}), "2 次 DiT")

    @staticmethod
    def engine_with(d, text):
        """An installed engine whose command line has this text."""
        (d / "engine" / "minimax_h3_mlx").mkdir(parents=True, exist_ok=True)
        (d / "engine" / "minimax_h3_mlx" / "generate_cli.py").write_text(text, encoding="utf-8")
        return d / "engine"

    @staticmethod
    def inputs(d):
        """voice.wav, pic.png and clip.mp4 (with sound) in d."""
        def run(*a):
            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-y", *a], check=True)
        run("-f", "lavfi", "-i", "sine=frequency=220:duration=2:sample_rate=32000", "-ac", "2", str(d / "voice.wav"))
        run("-f", "lavfi", "-i", "testsrc=size=480x864:rate=1", "-frames:v", "1", str(d / "pic.png"))
        run("-f", "lavfi", "-i", "testsrc=size=480x864:rate=24", "-f", "lavfi", "-i",
            "sine=frequency=330:duration=3:sample_rate=48000", "-t", "3", "-ac", "2", "-c:v", "libx264", "-pix_fmt",
            "yuv420p", "-c:a", "aac", str(d / "clip.mp4"))

    def test_every_route_gets_its_switches_and_its_loudness(self):
        """Clips off the 2-NFE path: the bit-identical switches and the int8 video VAE decode always; where the store is built also
        the W8A8 store of the FL2VA DiT, and up to the 480P area the decode's tighter tiles. One gain to -16 LUFS, at most 20 dB,
        on every clip that makes its own sound; none on a locked recording, an extension or a voice line."""
        import h3mac_audio as A
        d = Path(tempfile.mkdtemp(prefix="h3mac-routes-"))
        saved = h3mac.int8_ready, h3mac.ref_ready, A.ref_w8a8_ready, h3mac.ENGINE
        store = str(h3mac.MODELS / h3mac.FAST_W8A8)
        same = [f for f in h3mac.DRIVE_SAME_OUTPUT if f.startswith("--") and f != "--dit-cache-mb"]
        frames = dict(mode="frames", first="pic.png")
        pics = dict(mode="ref", inputs=["pic.png", "voice.wav"], prompt="@圖片1 says hello in the voice of @音訊1.")
        routes = [  # (job, takes the tighter tiles up to the 480P area, uses the FL2VA store, gets the gain)
            (dict(mode="text"), True, True, True), (dict(mode="text", seconds=10), True, True, True),
            (frames, True, True, True), (dict(frames, last="pic.png"), True, True, True), (pics, True, False, True),
            (dict(mode="ref", inputs=["clip.mp4"], prompt="A scene in the style of @影片1."), False, False, True),
            (dict(mode="ref", extend="clip.mp4", inputs=["pic.png"], prompt="@圖片1 waves."), False, False, False),
            (dict(mode="ref", inputs=["pic.png"], drive_audio="voice.wav", prompt="@圖片1 speaks @音訊1."), True, False, False),
            (dict(type="tts", prompt="<Subject 1> is a woman. She says <d>[Mandarin] 今天的天氣很好。</d>"), False, False, False)]
        try:
            self.inputs(d)
            h3mac.ref_ready, A.ref_w8a8_ready = lambda: True, lambda h: True
            h3mac.ENGINE = self.engine_with(d, 'add_argument("--audio-loudness-max-gain-db")')
            for on in (True, False):
                h3mac.int8_ready = lambda: on
                for profile, size in (("preview", "480P"), ("quality", "480P"), ("preview", "720P")):
                    for kw, small_int8, fl2va, gain in routes:
                        if size == "720P" and kw.get("inputs") == ["clip.mp4"]:
                            continue  # the planner refuses it: over REF_VIDEO_MAX_ROWS
                        job = text_job(aspect="9:16", resolution=size, **kw)
                        plan = h3mac.plan_job(job, profile, rng=random.Random(1), base=d, batch_ids=[job["id"]])
                        with self.subTest(on=on, profile=profile, size=size, **kw):
                            self.assertNotIn("skip", plan, plan.get("skip"))
                            cmd = [str(c) for c in h3mac.engine_cmd(plan, d / "o.mp4", d / "p.json")]
                            self.assertEqual(" ".join(cmd).count("--audio-loudness-lufs -16 --audio-loudness-max-gain-db 20"),
                                             int(gain))
                            self.assertEqual(cmd.count("--audio-loudness-lufs"), int(gain))
                            self.assertEqual(cmd[cmd.index("--steps") + 1], str(plan["steps"]))
                            self.assertFalse(plan.get("fast_path"))
                            for flag in ("--draft-resolution", "--turbo-lora-alpha", "--audio-extra-steps"):
                                self.assertNotIn(flag, cmd)
                            for flag in same + ["--adaln-disk-cache", "--video-vae-param-cache", "--w8a8-weights"]:
                                self.assertLessEqual(cmd.count(flag), 1)
                            if kw.get("type") != "tts" and not kw.get("drive_audio"):
                                # the 6 GB buffer cache only up to the clip size it was measured with
                                small = plan["dit_rows"] <= h3mac.DIT_CACHE_MAX_ROWS
                                self.assertEqual(small, size == "480P" and kw.get("seconds", 5) == 5
                                                 and "clip.mp4" not in (kw.get("extend"), *kw.get("inputs", ())))
                                self.assertEqual("--dit-cache-mb" in cmd, small)
                            if kw.get("type") == "tts" or kw.get("drive_audio"):
                                continue  # their switches have tests of their own
                            tight = on and small_int8 and size == "480P"
                            self.assertEqual([f for f in same if f not in cmd], [])
                            self.assertEqual([cmd.count(f) for f in h3mac.INT8_DECODE[:3]], [1, 1, 1])
                            self.assertEqual("--video-vae-tight-tiles" in cmd, tight)
                            self.assertEqual(store in cmd, on and fl2va)
        finally:
            h3mac.int8_ready, h3mac.ref_ready, A.ref_w8a8_ready, h3mac.ENGINE = saved
            shutil.rmtree(d, ignore_errors=True)

    def test_the_estimate_of_an_extension_is_close_to_the_measured_one(self):
        """M6 24 GB, 480x864, 5 s, two pictures and the 22 frames, four forwards: the engine took 356 s on a quiet host, 10.5 of
        them to encode the frames; the same clip took 6 % longer on a busy one. With convolutions the encode is 55.2 s."""
        import h3mac_audio as A
        saved = h3mac.int8_ready, A.ref_w8a8_on, h3mac.ENGINE
        home = Path(tempfile.mkdtemp(prefix="h3mac-estimate-"))
        try:
            h3mac.ENGINE = self.engine_with(home, h3mac.ENCODE_MATMUL[0])
            h3mac.int8_ready, A.ref_w8a8_on = lambda: True, lambda h: True
            rows = 2 * 17 * 23 + 2 * 405 + 7 * 405 + 80                          # both pictures, the 22 frames, 1 s of sound
            est = lambda *a: h3mac.faster_estimate_s(480, 864, 5, 5, 2, True, rows, *a) - h3mac.RUNNER_S  # noqa: E731
            self.assertGreater(est(22, True), 356.0)
            self.assertLess(est(22, True), 1.06 * 1.06 * 356.0)
            self.assertAlmostEqual(est(22, True) - est(0, True), 10.5, delta=0.1)
            self.assertGreater(est(22, True) - est(22, False), 10)               # the fast path's tighter tiles
            h3mac.ENGINE = home / "none"
            self.assertAlmostEqual(est(22, True) - est(0, True), 55.2, delta=0.1)
        finally:
            h3mac.int8_ready, A.ref_w8a8_on, h3mac.ENGINE = saved
            shutil.rmtree(home, ignore_errors=True)

    def test_later_engine_switches_go_only_where_they_were_checked(self):
        """The switches of engine v0.3.0 (h3mac.later_switches): none with an older engine or with H3MAC_FAST_PATH=0; with it,
        each only on its kinds of job and chips, once, and nothing the job had before changes."""
        import h3mac_audio as A
        d = Path(tempfile.mkdtemp(prefix="h3mac-later-"))
        saved = h3mac.int8_ready, h3mac.ref_ready, A.ref_w8a8_ready, h3mac.ENGINE, h3mac.fast_path_ready
        groups = {"dit": h3mac.LATER_DIT, "w8a8": h3mac.LATER_W8A8, "decode": h3mac.LATER_DECODE, "sound": h3mac.LATER_SOUND,
                  "mux": h3mac.LATER_MUX, "gpu": h3mac.LATER_GPU_POST}
        own = [f for flags in h3mac.LATER_CHIP_DECODER.values() for f in flags if f.startswith("--")]
        every = " ".join(dict.fromkeys([f for g in groups.values() for f in g if f.startswith("--")] + own))
        clip = {"dit", "w8a8", "decode", "sound", "mux", "gpu"}
        jobs = {  # what the finished command has, on a chip the frames-to-uint8 kernel was measured on
            "fast": (dict(mode="text"), clip), "text": (dict(mode="text", seconds=10), clip),
            "text 720P": (dict(mode="text", resolution="720P"), clip),
            "frames": (dict(mode="frames", first="pic.png"), clip),
            "pictures": (dict(mode="ref", inputs=["pic.png", "voice.wav"], prompt="@圖片1 says hello like @音訊1."), clip),
            "video": (dict(mode="ref", inputs=["clip.mp4"], prompt="Like @影片1."), clip),
            "extend": (dict(mode="ref", extend="clip.mp4", inputs=["pic.png"], prompt="@圖片1 waves."), clip - {"mux"}),
            "drive": (dict(mode="ref", inputs=["pic.png"], drive_audio="voice.wav", prompt="@圖片1 speaks @音訊1."),
                      {"dit", "w8a8", "decode", "gpu"}),
            "drive + video": (dict(mode="ref", inputs=["clip.mp4"], drive_audio="voice.wav", prompt="@影片1 speaks @音訊1."),
                              {"dit", "w8a8", "decode", "gpu"}),
            "line": (dict(type="tts", prompt=TTS_PROMPT), {"sound"})}

        def planned(kw):
            job = text_job(aspect="9:16", **{"resolution": "480P", **kw})
            plan = h3mac.plan_job(job, "preview", rng=random.Random(1), base=d, batch_ids=[job["id"]])
            self.assertNotIn("skip", plan, plan.get("skip"))
            return plan

        def command(plan, chip, engine):
            h3mac.ENGINE = self.engine_with(d, engine)
            with unittest.mock.patch.object(h3mac, "chip_name", lambda: chip):
                return [str(c) for c in h3mac.engine_cmd(plan, d / "o.mp4", d / "p.json")]
        try:
            self.inputs(d)
            h3mac.int8_ready = h3mac.ref_ready = h3mac.fast_path_ready = lambda: True
            A.ref_w8a8_ready = lambda h: True
            for name, (kw, has) in jobs.items():
                plan = planned(kw)
                self.assertEqual(plan.get("fast_path", False), name == "fast")
                with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):
                    stock = planned(kw)
                    self.assertEqual(command(stock, "Apple M5 Ultra", every), command(stock, "Apple M5 Ultra", ""))
                for chip in ("Apple M5 Ultra", "Apple M3 Ultra", "Apple M6", "Apple M5 Max", "Apple M6 Pro", ""):
                    with self.subTest(chip=chip, job=name):
                        before = command(plan, chip, "")
                        for missing in every.split():                        # one switch short: an engine in between
                            older = " ".join(f for f in every.split() if f != missing)
                            self.assertEqual(command(plan, chip, older), before)
                        cmd = command(plan, chip, every)
                        self.assertEqual(cmd[:len(before)], before)
                        added = [c for c in cmd[len(before):] if c.startswith("--")]
                        self.assertEqual([f for f in added if cmd.count(f) != 1], [])
                        for group, flags in groups.items():
                            there = group in has and (group != "gpu" or chip in h3mac.LATER_CHIP_DECODER)
                            self.assertEqual(" ".join(flags) in " ".join(cmd) or all(f in cmd for f in flags), there, group)
                            self.assertFalse(not there and set(flags) & set(added), group)    # and no part of it either
                        mine = h3mac.LATER_CHIP_DECODER.get(chip, []) if name == "fast" else []
                        self.assertEqual([f for f in own if f in cmd and f not in mine], [])
                        if mine:
                            self.assertIn(" ".join(mine), " ".join(cmd))
                        if name in ("fast", "text", "text 720P", "frames"):   # Ref2VA: test_a_big_mac_keeps_the_blocks
                            self.assertEqual("--sdpa-serial-heads" in cmd, chip == "Apple M5 Ultra")
        finally:
            h3mac.int8_ready, h3mac.ref_ready, A.ref_w8a8_ready, h3mac.ENGINE, h3mac.fast_path_ready = saved
            shutil.rmtree(d, ignore_errors=True)

    def test_one_attention_call_counts_every_row_of_a_text_or_keyframe_clip(self):
        """480x864: 405 rows a latent frame. 11 s has 82 of them + 2 x 462 rows of sound, 10 s has 72 + 2 x 405; each keyframe
        adds 405 rows and 405 vision tokens; the prompt fills it up to the limit: one call there, none with one byte more."""
        d = Path(tempfile.mkdtemp(prefix="h3mac-onecall-"))
        ready, engine = h3mac.fast_path_ready, h3mac.ENGINE
        every = [h3mac.LATER_DIT, h3mac.LATER_W8A8, h3mac.LATER_DECODE, h3mac.LATER_SOUND, h3mac.LATER_MUX,
                 h3mac.LATER_GPU_POST, *h3mac.LATER_CHIP_DECODER.values()]
        try:
            h3mac.fast_path_ready = lambda: False
            h3mac.ENGINE = self.engine_with(d, " ".join(f for group in every for f in group))
            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:duration=1",
                            "-frames:v", "1", str(d / "pic.png")], check=True)

            def planned(prompt, **kw):
                plan = h3mac.plan_job(text_job(aspect="9:16", resolution="480P", prompt=prompt, **kw), "preview", base=d)
                self.assertNotIn("skip", plan, plan.get("skip"))
                self.assertEqual((plan["width"], plan["height"], plan["prompt"][-1]), (480, 864, prompt[-1]))
                return plan

            def one_call(prompt, chip="Apple M5 Ultra", **kw):
                plan = planned(prompt, **kw)
                with unittest.mock.patch.object(h3mac, "chip_name", lambda: chip):
                    cmd = h3mac.engine_cmd(plan, d / "o.mp4", d / "p.json")
                self.assertIn("--stream-mux", cmd)
                return "--sdpa-serial-heads" in cmd
            first, both = dict(mode="frames", first="pic.png"), dict(mode="frames", first="pic.png", last="pic.png")
            for kw, seconds, rows in ((dict(mode="text"), 11, 82 * 405 + 2 * 462), (first, 11, 82 * 405 + 2 * 462 + 825),
                                      (both, 10, 72 * 405 + 2 * 405 + 2 * 825)):
                with self.subTest(**kw):
                    head = planned("x", seconds=seconds, **kw)["prompt"][:-1]     # the planner's line about the keyframes
                    left = 36000 - rows - len(head.encode("utf-8"))
                    self.assertTrue(one_call("x" * left, seconds=seconds, **kw))
                    self.assertFalse(one_call("x" * (left + 1), seconds=seconds, **kw))
                    self.assertTrue(one_call("字" * (left // 3), seconds=seconds, **kw))
                    self.assertFalse(one_call("字" * (left // 3 + 1), seconds=seconds, **kw))
                    self.assertFalse(one_call("x" * left, "Apple M3 Ultra", seconds=seconds, **kw))
                    # 12 s: 35,235 rows of picture alone, over the limit with the sound
                    self.assertLess(planned("x", seconds=12, **kw)["dit_rows"], 36000)
                    self.assertFalse(one_call("x", seconds=12, **kw))
        finally:
            h3mac.fast_path_ready, h3mac.ENGINE = ready, engine
            shutil.rmtree(d, ignore_errors=True)

    def test_the_6_gb_cache_stops_at_the_measured_number_of_rows(self):
        d = Path(tempfile.mkdtemp(prefix="h3mac-rows-"))
        ready, h3mac.ref_ready = h3mac.ref_ready, lambda: True
        try:
            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:duration=1",
                            "-frames:v", "1", str(d / "0.png")], check=True)
            for n in range(1, 9):
                shutil.copy(d / "0.png", d / f"{n}.png")
            for n, cached in ((1, True), (9, False)):
                job = text_job(mode="ref", aspect="9:16", inputs=[f"{i}.png" for i in range(n)],
                               prompt=" ".join(f"@圖片{i + 1}" for i in range(n)) + " wave.")
                plan = h3mac.plan_job(job, "preview", rng=random.Random(1), base=d, batch_ids=[job["id"]])
                self.assertNotIn("skip", plan, plan.get("skip"))
                cmd = h3mac.engine_cmd(plan, d / "o.mp4", d / "p.json")
                self.assertEqual((cmd.count("--ref-image"), "--dit-cache-mb" in cmd, "6144" in cmd), (n, cached, cached))
            square = h3mac.plan_job(text_job(aspect="1:1", seconds=10), "preview", base=d)  # 480x480, 16,200 rows
            self.assertNotIn("--dit-cache-mb", h3mac.engine_cmd(square, d / "o.mp4", d / "p.json"))
        finally:
            h3mac.ref_ready = ready
            shutil.rmtree(d, ignore_errors=True)

    def test_the_time_estimates_are_the_measured_ones(self):
        import h3mac_audio as A
        saved = h3mac.int8_ready, A.ref_w8a8_on
        rows = [((864, 480, 5, 9), 415.0), ((864, 480, 5, 5, 1), 243.7), ((864, 480, 5, 5, 2), 266.4),  # M6 24 GB, engine
                ((480, 864, 5, 5, 1, True), 267.0), ((480, 864, 5, 5, 9, True), 483.7), ((864, 480, 10, 5), 644.2),
                ((1280, 704, 5, 5), 4 * 168.3 + 79.1)]                # see MEASURED_LARGE_INT8
        fast = [((864, 480, 5), 136.4), ((864, 480, 10), 345.6), ((1280, 704, 5), 427.0)]
        try:
            h3mac.int8_ready, A.ref_w8a8_on = lambda: True, lambda h: True
            for args, measured in rows:
                self.assertAlmostEqual(h3mac.faster_estimate_s(*args), measured + h3mac.RUNNER_S, delta=0.02 * measured)
            for args, start, measured in (((864, 480, 5, 5, 1), (576, 320, 1), 203.1), ((864, 480, 10, 5, 1), (576, 320, 1), 543.7),
                                         ((1280, 704, 5, 5, 1), (864, 480, 1), 690.5)):
                self.assertAlmostEqual(h3mac.faster_estimate_s(*args, start=start), measured + h3mac.RUNNER_S, delta=0.05 * measured)
            with unittest.mock.patch.object(h3mac, "engine_knows", lambda flags: True):
                for args, measured in fast:
                    self.assertAlmostEqual(h3mac.fast_estimate_s(*args), measured + h3mac.RUNNER_S, delta=0.05 * measured)
            quality = h3mac.plan_job(text_job(), "quality")
            self.assertEqual(quality["estimate_s"], h3mac.faster_estimate_s(864, 480, 5, 9))
            with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):  # the numbers from before
                self.assertIsNone(h3mac.faster_estimate_s(864, 480, 5, 9))
                self.assertEqual(h3mac.plan_job(text_job(), "quality")["estimate_s"], 120.0 + 8 * 92.5)
            A.ref_w8a8_on = lambda h: False                              # the BF16 Ref2VA DiT: not measured with them
            self.assertIsNone(h3mac.faster_estimate_s(480, 864, 5, 5, 1, True))
        finally:
            h3mac.int8_ready, A.ref_w8a8_on = saved

    def test_the_time_estimates_follow_the_chip(self):
        import h3mac_audio as A
        spoken = "She looks up. <d>[English] We open at nine.</d>"
        texts = [((864, 480, 5), 28.4), ((864, 480, 10), 67.3), ((1280, 704, 5), 83.5), ((864, 480, 5, True), 20.9)]
        clips = [((480, 864, 5, 5, 1), 34.7), ((480, 864, 5, 5, 1, spoken), 38.1), ((480, 864, 10, 5, 1), 104.6)]
        everything = unittest.mock.patch.multiple(h3mac, engine_knows=lambda f: True, int8_ready=lambda: True,
                                                  adapter_ready=lambda *a, **k: True)
        chip = lambda name: unittest.mock.patch.object(h3mac, "chip_name", lambda: name)  # noqa: E731
        with everything, unittest.mock.patch.object(A, "ref_w8a8_on", lambda h: True), chip("Apple M5 Ultra"):  # 256 GB, whole jobs
            for args, seconds in texts:
                self.assertAlmostEqual(h3mac.here_s(h3mac.fast_estimate_s(*args)), seconds, delta=0.06 * seconds)
            for args, seconds in clips:
                self.assertAlmostEqual(h3mac.here_s(h3mac.clip_estimate_s(*args)), seconds, delta=0.08 * seconds)
            self.assertAlmostEqual(h3mac.here_s(h3mac.faster_estimate_s(480, 864, 5, 5, 1, True)), 50.7, delta=3)
            self.assertAlmostEqual(h3mac.here_s(h3mac.TTS_EST_S[True]), 7.1, delta=0.5)
        jobs = [text_job(), text_job(id="long", seconds=10)]
        said, seconds = {}, {}
        for name in ("Apple M6", "Apple M5 Ultra", "Apple M6 Pro", ""):
            with chip(name):
                plans = {j["id"]: h3mac.plan_job(j, "quality") for j in jobs}
                said[name], seconds[name] = h3mac.spec_summary({"jobs": jobs}, plans, "quality"), plans["shot01"]["estimate_s"]
                self.assertEqual(h3mac.estimate_measured(), name in ("Apple M6", "Apple M5 Ultra"))
        self.assertEqual(seconds["Apple M6"], h3mac.clip_estimate_s(864, 480, 5, 9, 0))
        self.assertAlmostEqual(seconds["Apple M5 Ultra"], 4 + 0.178 * seconds["Apple M6"])
        self.assertEqual(seconds["Apple M6 Pro"], seconds["Apple M6"])                       # nobody timed it: the M6's, and said so
        self.assertIn("Apple M6 Pro 沒有量過", said["Apple M6 Pro"])
        self.assertIn("這顆晶片 沒有量過", said[""])
        self.assertNotIn("沒有量過", said["Apple M6"] + said["Apple M5 Ultra"])

    def test_the_estimate_of_a_reference_job_whose_picture_is_not_made_yet(self):
        import h3mac_audio as A
        saved = h3mac.int8_ready, A.ref_w8a8_on, h3mac.ref_ready
        d = Path(tempfile.mkdtemp(prefix="h3mac-later-"))
        try:
            h3mac.int8_ready, A.ref_w8a8_on, h3mac.ref_ready = lambda: True, lambda h: True, lambda: True
            for name, src in (("voice.wav", "sine=duration=3"), ("dance.mp4", "testsrc=size=480x864:rate=24:duration=2")):
                subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", src, str(d / name)], check=True)
            for inputs, pictures in ((["@pic"], 1), (["@pic", "voice.wav"], 1), (["@pic", "@pic2"], 2), (["@pic", "dance.mp4"], None)):
                job = text_job(mode="ref", aspect="9:16", inputs=inputs, prompt="@圖片1 waves.")
                p = h3mac.plan_job(job, "preview", base=d, batch_ids=["pic", "pic2", job["id"]])
                self.assertTrue(p.get("deferred"), p)
                if pictures:
                    self.assertEqual(p["estimate_s"], h3mac.faster_estimate_s(480, 864, 5, 5, pictures, True))
                else:   # the reference video on disk is counted: its rows and its encode
                    self.assertGreater(p["estimate_s"], h3mac.faster_estimate_s(480, 864, 5, 5, 1, True) + 100)
        finally:
            h3mac.int8_ready, A.ref_w8a8_on, h3mac.ref_ready = saved
            shutil.rmtree(d, ignore_errors=True)

    def test_the_loudness_off_the_fast_path_waits_for_an_engine_with_the_limit(self):
        d = Path(tempfile.mkdtemp(prefix="h3mac-loud-"))
        saved = h3mac.ENGINE, h3mac.LOUDNESS, h3mac.fast_path_ready, h3mac.ref_ready
        shared, limit = ["--audio-loudness-lufs", "-20"], ["--audio-loudness-max-gain-db", "20"]
        try:
            h3mac.LOUDNESS, h3mac.fast_path_ready, h3mac.ref_ready = shared, lambda: True, lambda: True
            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:duration=1",
                            "-frames:v", "1", str(d / "pic.png")], check=True)
            jobs = [(text_job(), True), (text_job(aspect="1:1"), False),
                    (text_job(mode="ref", inputs=["pic.png"], prompt="@圖片1 waves."), False)]
            for text, known in ((None, False), ("--audio-loudness-lufs", False),
                                ("--audio-loudness-lufs --audio-loudness-max-gain-db", True)):
                h3mac.ENGINE = self.engine_with(d, text) if text else d / "none"
                for job, fast in jobs:
                    with self.subTest(engine=text, fast=fast, mode=job["mode"]):
                        plan = h3mac.plan_job(job, "preview", rng=random.Random(1), base=d, batch_ids=[job["id"]])
                        self.assertEqual(bool(plan.get("fast_path")), fast)
                        cmd = h3mac.engine_cmd(plan, d / "o.mp4", d / "p.json")
                        at = cmd.index("--audio-loudness-lufs") if "--audio-loudness-lufs" in cmd else len(cmd)
                        # the fast path: always the same command; the others: both flags or neither
                        want = shared if fast else (shared + limit) * known
                        self.assertEqual([c for c in cmd[at:at + 4] if c in shared + limit], want)
                        self.assertEqual(limit[0] in cmd, known and not fast)
        finally:
            h3mac.ENGINE, h3mac.LOUDNESS, h3mac.fast_path_ready, h3mac.ref_ready = saved
            shutil.rmtree(d, ignore_errors=True)

    def test_the_gain_the_engine_applied_is_read_from_its_log(self):
        d = Path(tempfile.mkdtemp(prefix="h3mac-gain-"))
        try:
            (d / "a.log").write_text("  audio loudness -45.20 LUFS, true peak -31.90 dBTP -> gain +29.20 dB -> -16.00 LUFS, "
                                     "-2.70 dBTP (target -16.0 LUFS)\n", encoding="utf-8")
            (d / "b.log").write_text("  audio loudness -inf LUFS, true peak -90.10 dBTP -> gain +0.00 dB -> -inf LUFS, "
                                     "-90.10 dBTP (target -16.0 LUFS)\n", encoding="utf-8")
            (d / "l.log").write_text("  audio loudness -54.90 LUFS, true peak -33.30 dBTP -> gain +20.00 dB, limited to the "
                                     "+20.0 dB maximum gain -> -34.90 LUFS, -13.30 dBTP (target -16.0 LUFS)\n", encoding="utf-8")
            (d / "c.log").write_text("no such line\n", encoding="utf-8")
            self.assertEqual(h3mac.loudness_gain(d / "a.log"), {"lufs": -45.2, "true_peak_dbtp": -31.9, "gain_db": 29.2})
            self.assertEqual(h3mac.loudness_gain(d / "b.log"), {"lufs": None, "true_peak_dbtp": -90.1, "gain_db": 0.0})
            self.assertEqual(h3mac.loudness_gain(d / "l.log"), {"lufs": -54.9, "true_peak_dbtp": -33.3, "gain_db": 20.0})
            self.assertIsNone(h3mac.loudness_gain(d / "c.log"))
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_the_int8_store_and_the_switch_decide_the_int8_parts(self):
        models, env = h3mac.MODELS, os.environ.pop("H3MAC_FAST_PATH", None)
        h3mac.MODELS = Path(tempfile.mkdtemp(prefix="h3mac-models-"))
        try:
            self.assertFalse(h3mac.int8_ready())
            (h3mac.MODELS / h3mac.FAST_W8A8).mkdir()
            files = h3mac.fast_w8a8_missing()
            for f in files:
                self.assertFalse(h3mac.int8_ready(), f"without {f}")
                (h3mac.MODELS / h3mac.FAST_W8A8 / f).write_text("x")
            self.assertEqual(len(files), 51)
            self.assertTrue(h3mac.int8_ready())
            self.assertFalse(h3mac.fast_path_ready())  # the 2-NFE path also needs its LoRA
            os.environ["H3MAC_FAST_PATH"] = "0"
            self.assertFalse(h3mac.int8_ready())
        finally:
            os.environ.pop("H3MAC_FAST_PATH", None)
            if env is not None:
                os.environ["H3MAC_FAST_PATH"] = env
            shutil.rmtree(h3mac.MODELS, ignore_errors=True)
            h3mac.MODELS = models


class Picture(unittest.TestCase):
    """Image jobs (P-Image-OSS): planned by h3graph.plan_picture like Colab, run by scripts/generate_image.py."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-img-"))
        ff = h3mac.ffmpeg_exe()
        for name, size in (("cat.png", "640x480"), ("hat.png", "300x600"), ("big.png", "4000x3000")):
            subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:duration=1",
                            "-frames:v", "1", str(self.dir / name)], check=True)
        self._ready = h3mac.image_ready, h3mac.image_merged_ready
        h3mac.image_ready = lambda: True
        h3mac.image_merged_ready = lambda: False  # the LoRA route unless a test builds a store

    def tearDown(self):
        h3mac.image_ready, h3mac.image_merged_ready = self._ready
        shutil.rmtree(self.dir, ignore_errors=True)

    def job(self, **kw):
        return dict({"id": "img01", "type": "image", "prompt": "A red fox in fresh snow, morning light.", "seed": 5}, **kw)

    def test_text_to_image_uses_the_colab_size_keys(self):
        p = h3mac.plan_job(self.job(aspect="16:9"), "preview", base=self.dir)
        self.assertNotIn("skip", p)
        self.assertEqual((p["task"], p["width"], p["height"], p["seed"]), ("T2I", 2048, 1152, 5))  # "2K" long side
        self.assertEqual(p["images"], [])
        self.assertEqual(p["prompt"], self.job()["prompt"])
        self.assertEqual(p["rows"], len(p["prompt"].encode()) // 3 + 4 + 64 * 36)
        p = h3mac.plan_job(self.job(size="1K"), "preview", base=self.dir)
        self.assertEqual((p["width"], p["height"]), (1024, 1024))  # aspect auto without a picture: square

    def test_an_edit_follows_picture_1_and_the_mention_order(self):
        job = self.job(inputs=["cat.png", "hat.png"], prompt="Put the hat from @圖片2 on the cat in @圖片1.")
        p = h3mac.plan_job(job, "preview", base=self.dir)
        self.assertEqual(p["task"], "Edit")
        self.assertIn("the hat from <Picture 1> on the cat in <Picture 2>", p["prompt"])
        self.assertEqual([h3mac.image_size(x) for x in p["images"]], [(300, 600), (640, 480)])  # hat first, then cat
        self.assertEqual((p["width"], p["height"]), (1024, 2048))  # aspect auto: picture 1 (the hat) is 1:2
        cmd = h3mac.image_engine_cmd(p, Path("/x/o.png"), Path("/x/r.json"), Path("/x/prompt.txt"))
        self.assertTrue(cmd[1].endswith("scripts/generate_image.py"))
        self.assertEqual([cmd[i + 1] for i, c in enumerate(cmd) if c == "--image"],
                         [str(Path(x).resolve()) for x in p["images"]])
        for flag, value in (("--lora", h3mac.IMAGE_LORA), ("--w8a8-weights", h3mac.MODELS / h3mac.FAST_W8A8),
                            ("--p-image", h3mac.IMAGE_DIR), ("--prompt-file", "/x/prompt.txt"), ("--width", "1024"),
                            ("--height", "2048"), ("--seed", "5"), ("--max-rows", str(h3mac.IMAGE_MAX_ROWS))):
            self.assertEqual(cmd[cmd.index(flag) + 1], str(value))
        self.assertNotIn(p["prompt"], cmd)  # the prompt goes through a file, never argv

    def test_progress_ignores_the_time_counters_and_short_estimates_are_seconds(self):
        log = self.dir / "e.log"
        log.write_text("  step 8/8  1.5s\nwrote x.png\n        30.10 real         6.87 user\n"
                       "         28812873768  peak memory footprint\n", encoding="utf-8")
        self.assertEqual(h3mac.last_status(log, skip_time=True), "wrote x.png")
        self.assertEqual(h3mac.fmt_estimate(17.4), "17 秒")
        self.assertEqual(h3mac.fmt_estimate(272), "5 分鐘")

    def test_references_after_picture_1_are_counted_at_1_mp(self):
        p = h3mac.plan_job(self.job(inputs=["big.png", "big.png"], prompt="Put @圖片2 into @圖片1."), "preview",
                           base=self.dir)
        w, h = p["width"], p["height"]
        first = h3mac.size_within_area(4000, 3000, w * h)
        extra = h3mac.size_within_area(4000, 3000, h3mac.IMAGE_EXTRA_REF_PIXELS)
        vision = h3mac.size_within_area(4000, 3000, h3mac.IMAGE_VISION_PIXELS)
        expect = (len(p["prompt"].encode()) // 3 + 4 + (w // 32) * (h // 32)
                  + (first[0] // 32) * (first[1] // 32) + (extra[0] // 32) * (extra[1] // 32)
                  + 2 * ((vision[0] // 32) * (vision[1] // 32) + 8))
        self.assertEqual(p["rows"], expect)
        cmd = h3mac.image_engine_cmd(p, Path("/x/o.png"), Path("/x/r.json"), Path("/x/prompt.txt"))
        self.assertEqual(cmd[cmd.index("--extra-ref-max-pixels") + 1], "1048576")

    def test_attention_split_follows_the_measured_crossover(self):
        self.assertEqual(h3mac.image_sdpa_heads(4133, "Apple M6"), "0")   # one call is faster below ~7k rows on the M6
        self.assertEqual(h3mac.image_sdpa_heads(14300, "Apple M6"), "1")  # one head per call above
        self.assertEqual(h3mac.image_sdpa_heads(20000, "Apple M5 Ultra"), "0")  # one call at every size measured
        p = h3mac.plan_job(self.job(size="1K"), "preview", base=self.dir)
        cmd = h3mac.image_engine_cmd(p, Path("/x/o.png"), Path("/x/r.json"), Path("/x/prompt.txt"))
        self.assertEqual(cmd[cmd.index("--sdpa-serial-heads") + 1], "0")

    def test_the_merged_route_needs_no_lora_files(self):
        h3mac.image_ready = self._ready[0]
        saved = {k: getattr(h3mac, k) for k in ("MODELS", "IMAGE_DIR", "IMAGE_LORA", "image_engine_ready",
                                                "image_merged_ready")}
        models = self.dir / "models"
        te = models / "P-Image-OSS" / "text_encoder"
        for folder, _, _, _, need in h3mac.IMAGE_ASSETS:
            for f in need:
                (models / folder / f).parent.mkdir(parents=True, exist_ok=True)
                (models / folder / f).write_text("{}")
        (te / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-1.safetensors"}}))
        (te / "model-1.safetensors").write_text("x")
        try:
            h3mac.MODELS, h3mac.IMAGE_DIR = models, models / "P-Image-OSS"
            h3mac.IMAGE_LORA = models / "P-Image-OSS-LoRA-PEFT" / "p-image-oss-lora-peft.safetensors"  # absent
            h3mac.image_engine_ready = lambda: True
            h3mac.image_merged_ready = lambda: True
            self.assertTrue(h3mac.image_ready())
            h3mac.image_merged_ready = lambda: False  # no merged store and no LoRA: not ready
            self.assertFalse(h3mac.image_ready())
            h3mac.IMAGE_LORA.parent.mkdir()
            h3mac.IMAGE_LORA.write_text("x")
            store = models / h3mac.FAST_W8A8
            store.mkdir()
            (store / "block_000.safetensors").write_text("x")
            self.assertFalse(h3mac.image_ready(), "the LoRA route needs the whole W8A8 store")
            for f in h3mac.fast_w8a8_missing():
                (store / f).write_text("x")
            self.assertTrue(h3mac.image_ready())
        finally:
            for k, v in saved.items():
                setattr(h3mac, k, v)
            h3mac.image_ready = lambda: True

    def test_a_verified_merged_store_replaces_the_run_time_lora(self):
        p = h3mac.plan_job(self.job(size="1K"), "preview", base=self.dir)
        saved = h3mac.IMAGE_MERGED, h3mac.IMAGE_MERGED_DIGEST
        store = self.dir / "store"
        store.mkdir()
        (store / "block_000.safetensors").write_bytes(b"x" * 10)
        entry = {"file": "block_000.safetensors", "sha256": "ab" * 32, "bytes": 10}
        (store / "w8a8_manifest.json").write_text(json.dumps({"blocks": {"0": entry}, "refiner": {}}))
        import hashlib
        good = hashlib.sha256(f"block_000.safetensors {'ab' * 32} 10\n".encode()).hexdigest()
        h3mac.image_merged_ready = self._ready[1]  # the real check
        try:
            h3mac.IMAGE_MERGED, h3mac.IMAGE_MERGED_DIGEST = store, good
            h3mac._merged_ok.clear()
            cmd = h3mac.image_engine_cmd(p, Path("/x/o.png"), Path("/x/r.json"), Path("/x/prompt.txt"))
            self.assertEqual(cmd[cmd.index("--w8a8-weights") + 1], str(store))
            self.assertNotIn("--lora", cmd)
            h3mac.IMAGE_MERGED_DIGEST = "0" * 64  # a different build: fall back to the LoRA route
            h3mac._merged_ok.clear()
            cmd = h3mac.image_engine_cmd(p, Path("/x/o.png"), Path("/x/r.json"), Path("/x/prompt.txt"))
            self.assertEqual(cmd[cmd.index("--lora") + 1], str(h3mac.IMAGE_LORA))
        finally:
            h3mac.IMAGE_MERGED, h3mac.IMAGE_MERGED_DIGEST = saved
            h3mac._merged_ok.clear()

    def test_estimate_follows_the_measured_ladder(self):
        streamed = dict(resident=False, stream_resident=False)
        # M6, blocks streamed, engine with the prefetch fix (2026-12-21): 1K 27.4 s, 2K 79.8 s
        for rows, px, measured in ((1061, 1024 ** 2, 27.4), (4135, 2048 ** 2, 79.8)):
            self.assertAlmostEqual(h3mac.image_estimate_s(rows, pixels=px, **streamed), measured, delta=2.0)
        self.assertAlmostEqual(h3mac.image_estimate_s(1061, pixels=1024 ** 2, resident=False, stream_resident=True),
                               24.0, delta=1.5)
        self.assertAlmostEqual(h3mac.image_estimate_s(4133, pixels=2048 ** 2, resident=True), 16.6, delta=1.5)
        self.assertAlmostEqual(h3mac.image_estimate_s(14267, pixels=2048 ** 2, picture_pixels=2 * 2048 ** 2,
                                                      resident=True), 84.7, delta=5)
        self.assertGreater(h3mac.image_estimate_s(9300, pixels=2048 ** 2, picture_pixels=2048 ** 2, **streamed),
                           h3mac.image_estimate_s(4135, pixels=2048 ** 2, **streamed))
        # never above the times measured before the prefetch fix (2K edit 281.7 s, 2.7K 193.7 s)
        self.assertLess(h3mac.image_estimate_s(9193, pixels=2048 ** 2, picture_pixels=2048 ** 2, **streamed), 281.7)
        self.assertLess(h3mac.image_estimate_s(7262, pixels=2720 ** 2, **streamed), 193.7)

    def test_blocks_stay_loaded_only_on_a_mac_with_the_memory(self):
        small = h3mac.image_memory_flags(24, rows=1061)
        self.assertEqual(small[:2], ["--memory-limit-gb", "16"])
        self.assertNotIn("--w8a8-tile", small)
        self.assertEqual(small[small.index("--dit-resident-gb") + 1], "10")
        self.assertNotIn("--dit-resident-gb", h3mac.image_memory_flags(24, rows=4135))  # the read hides behind the work
        self.assertNotIn("--dit-resident-gb", h3mac.image_memory_flags(16, rows=1061))
        self.assertNotIn("--stream-block-group-size", small)
        big = h3mac.image_memory_flags(256)
        self.assertEqual(big[big.index("--stream-block-group-size") + 1], "50")
        self.assertEqual(big[big.index("--memory-limit-gb") + 1], "120")
        self.assertIn("--block-async-eval", big)

    def test_unmentioned_and_non_picture_inputs_are_warned_about(self):
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                        str(self.dir / "v.wav")], check=True)
        p = h3mac.plan_job(self.job(inputs=["cat.png", "hat.png", "v.wav"], prompt="Make @圖片1 a watercolor."),
                           "preview", base=self.dir)
        w = " ".join(p["warnings"])
        self.assertIn("v.wav", w)
        self.assertIn("hat.png", w)
        self.assertEqual(len(p["images"]), 1)

    def test_too_many_rows_for_this_mac_is_a_skip_with_the_numbers(self):
        job = self.job(inputs=["big.png"] * 8, size="2.7K", prompt="Combine every picture into one dinner scene.")
        self.assertNotIn("skip", h3mac.plan_job(job, "preview", base=self.dir))  # ~29.6k rows with 1 MP references
        saved = h3mac.IMAGE_MAX_ROWS
        h3mac.IMAGE_MAX_ROWS = 20000
        try:
            p = h3mac.plan_job(job, "preview", base=self.dir)
        finally:
            h3mac.IMAGE_MAX_ROWS = saved
        self.assertIn("上限", p["skip"])
        self.assertIn("列", p["skip"])
        self.assertIn("找不到", h3mac.plan_job(self.job(inputs=["nope.png"]), "preview", base=self.dir)["skip"])
        self.assertIn("8", h3mac.plan_job(self.job(inputs=["cat.png"] * 9), "preview", base=self.dir)["skip"])

    def test_a_picture_made_earlier_in_the_batch_feeds_frames_and_edits(self):
        ids = ["img01", "edit01", "clip01"]
        edit = self.job(id="edit01", inputs=["@img01"], prompt="Make it night.")
        clip = text_job(id="clip01", mode="frames", first="@img01")
        self.assertTrue(h3mac.plan_job(edit, "preview", base=self.dir, batch_ids=ids).get("deferred"))
        self.assertTrue(h3mac.plan_job(clip, "preview", base=self.dir, batch_ids=ids).get("deferred"))
        (self.dir / "out").mkdir()
        shutil.copy(self.dir / "cat.png", self.dir / "out" / "img01.png")
        p = h3mac.plan_job(edit, "preview", base=self.dir, batch_ids=ids)
        self.assertEqual((p["task"], len(p["images"])), ("Edit", 1))
        p = h3mac.plan_job(clip, "preview", base=self.dir, batch_ids=ids)
        self.assertNotIn("deferred", p)
        self.assertEqual(p["images"][0][1], "first")

    def test_a_rerun_never_reads_the_picture_an_earlier_run_left(self):
        (self.dir / "out").mkdir()
        shutil.copy(self.dir / "cat.png", self.dir / "out" / "img01.png")  # from an earlier run (--force reruns img01)
        ids = ["img01", "edit01"]
        edit = self.job(id="edit01", inputs=["@img01"], prompt="Make it night.")
        h3mac.RUN_STATE["pending"] = {"img01", "edit01"}
        try:
            self.assertTrue(h3mac.plan_job(edit, "preview", base=self.dir, batch_ids=ids).get("deferred"))
            h3mac.RUN_STATE["pending"].discard("img01")
            h3mac.RUN_STATE["failed"].add("img01")  # img01 failed this time: the old file must not be used
            self.assertTrue(h3mac.plan_job(edit, "preview", base=self.dir, batch_ids=ids).get("deferred"))
            self.assertIn("沒有做出來", h3mac.deferred_reason(edit, [self.job(), edit]))
            h3mac.RUN_STATE["failed"].clear()  # img01 done this run
            self.assertEqual(h3mac.plan_job(edit, "preview", base=self.dir, batch_ids=ids)["task"], "Edit")
        finally:
            h3mac.RUN_STATE["pending"], h3mac.RUN_STATE["failed"] = set(), set()

    def test_an_unknown_id_is_not_found_and_a_later_one_says_so(self):
        p = h3mac.plan_job(self.job(inputs=["@nope"]), "preview", base=self.dir, batch_ids=["img01"])
        self.assertIn("找不到", p["skip"])
        jobs = [self.job(id="edit01", inputs=["@img02"]), self.job(id="img02")]
        self.assertIn("排在這一段後面", h3mac.deferred_reason(jobs[0], jobs))
        for wants in ({"voices": ["@line02"]}, {"drive_audio": "@line02"}):  # a sound of the batch is named too
            clip = self.job(id="clip01", type="video", **wants)
            self.assertIn("@line02 排在這一段後面", h3mac.deferred_reason(clip, [clip, self.job(id="line02", type="tts")]))

    def test_an_engine_without_the_image_path_skips_with_its_own_reason(self):
        h3mac.image_ready = self._ready[0]
        saved = h3mac.image_engine_ready
        h3mac.image_engine_ready = lambda: False
        try:
            self.assertEqual(h3mac.plan_job(self.job(), "preview", base=self.dir)["skip"], h3mac.SKIP["image_engine"])
        finally:
            h3mac.image_engine_ready = saved
            h3mac.image_ready = lambda: True

    def test_a_picture_made_earlier_in_the_batch_is_a_reference_for_a_ref_clip(self):
        ids = ["img01", "clip01"]
        clip = {"id": "clip01", "type": "video", "mode": "ref", "seconds": 5, "aspect": "9:16", "resolution": "480P",
                "seed": 3, "inputs": ["@img01"], "prompt": "@圖片1 waves at the camera."}
        saved = h3mac.ref_ready
        h3mac.ref_ready = lambda: True
        try:
            self.assertTrue(h3mac.plan_job(clip, "preview", base=self.dir, batch_ids=ids).get("deferred"))
            (self.dir / "out").mkdir()
            shutil.copy(self.dir / "hat.png", self.dir / "out" / "img01.png")
            p = h3mac.plan_job(clip, "preview", base=self.dir, batch_ids=ids)
        finally:
            h3mac.ref_ready = saved
        self.assertNotIn("deferred", p)
        self.assertEqual(p["task"], "Ref2VA")
        self.assertEqual([h3mac.image_size(x) for x in p["ref_images"]], [(300, 600)])  # the picture made by img01

    def run_batch(self, jobs, outcomes, force=False):
        """run() on a manifest with fake engine runs: outcomes[id] is a picture file to 'make', or None to fail."""
        (self.dir / "manifest.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        seen = {}

        def fake_run_image_job(j, plan, work, out_dir, t_batch, lock_fd=None):
            seen[j["id"]] = plan
            src = outcomes.get(j["id"])
            if src is None:
                return {"type": "image", "status": "error", "error": "engine failed"}
            shutil.copy(self.dir / src, out_dir / f"{j['id']}.png")
            return {"type": "image", "status": "done", "file": f"{j['id']}.png", "seconds_used": 1.0}

        saved = (h3mac.run_image_job, h3mac.check)
        h3mac.run_image_job, h3mac.check = fake_run_image_job, lambda *a, **k: True
        try:
            h3mac.run(type("A", (), {"manifest": str(self.dir / "manifest.json"), "force": force,
                                     "confirmed": True, "profile": "preview"})())
        finally:
            h3mac.run_image_job, h3mac.check = saved
        return json.loads((self.dir / "out" / "results.json").read_text(encoding="utf-8")), seen

    def test_run_chains_a_picture_into_the_next_edit(self):
        jobs = [self.job(), self.job(id="edit01", inputs=["@img01"], prompt="Make it night.")]
        res, seen = self.run_batch(jobs, {"img01": "hat.png", "edit01": "cat.png"})
        self.assertEqual((res["img01"]["status"], res["edit01"]["status"]), ("done", "done"))
        self.assertEqual(h3mac.image_size(seen["edit01"]["images"][0]), (300, 600))  # the picture img01 made
        self.assertEqual(h3mac.RUN_STATE, {"pending": set(), "failed": set(), "pixels": set(), "sizes": {}})

    def test_run_skips_an_edit_whose_picture_failed(self):
        jobs = [self.job(), self.job(id="edit01", inputs=["@img01"], prompt="Make it night.")]
        res, seen = self.run_batch(jobs, {"img01": None, "edit01": "cat.png"})
        self.assertEqual(res["img01"]["status"], "error")
        self.assertEqual(res["edit01"]["status"], "skipped")
        self.assertIn("@img01", res["edit01"]["reason"])
        self.assertNotIn("edit01", seen)

    def test_force_rerun_never_edits_the_old_picture(self):
        (self.dir / "out").mkdir()
        shutil.copy(self.dir / "cat.png", self.dir / "out" / "img01.png")  # left by an earlier run
        jobs = [self.job(), self.job(id="edit01", inputs=["@img01"], prompt="Make it night.")]
        res, seen = self.run_batch(jobs, {"img01": None, "edit01": "cat.png"}, force=True)
        self.assertEqual(res["edit01"]["status"], "skipped")  # img01 failed this time: not the old cat.png
        res, seen = self.run_batch(jobs, {"img01": "hat.png", "edit01": "cat.png"}, force=True)
        self.assertEqual(res["edit01"]["status"], "done")
        self.assertEqual(h3mac.image_size(seen["edit01"]["images"][0]), (300, 600))  # the new picture

    FAKE_ENGINE = r"""
import json, struct, sys, zlib
from pathlib import Path
def png(path, w, h):
    raw = b"".join(b"\x00" + b"\x80\x40\x20" * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
args = sys.argv[1:]
Path(Path(__file__).parent / "argv.json").write_text(json.dumps(args))
items = json.loads(Path(args[args.index("--batch") + 1]).read_text())
fail_after = int((Path(__file__).parent / "fail_after").read_text()) if (Path(__file__).parent / "fail_after").exists() else 99
for n, it in enumerate(items):
    if n >= fail_after:
        print("boom"); sys.exit(3)
    print(f"  step 8/8  0.1s", flush=True)
    png(it["out"], it["width"], it["height"])
    Path(it["json"]).write_text(json.dumps({"seconds": {"total": 1.5 + n}}))
    print(f"wrote {it['out']}", flush=True)
"""

    def fake_engine(self, fail_after=None):
        engine = self.dir / "engine"
        (engine / "scripts").mkdir(parents=True, exist_ok=True)
        (engine / "scripts" / "generate_image.py").write_text(self.FAKE_ENGINE, encoding="utf-8")
        if fail_after is not None:
            (engine / "scripts" / "fail_after").write_text(str(fail_after))
        return engine

    def run_with_fake_engine(self, jobs, fail_after=None):
        engine = self.fake_engine(fail_after)
        (self.dir / "manifest.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        saved = (h3mac.ENGINE, h3mac.PY, h3mac.check, h3mac.run_image_job)
        single = []
        h3mac.ENGINE, h3mac.PY, h3mac.check = engine, Path(sys.executable), (lambda *a, **k: True)
        def one(j, plan, work, out_dir, *a, **k):
            single.append(j["id"])
            shutil.copy(self.dir / "hat.png", out_dir / f"{j['id']}.png")
            return {"type": "image", "status": "done", "file": f"{j['id']}.png", "seconds_used": 1.0}

        h3mac.run_image_job = one
        try:
            h3mac.run(type("A", (), {"manifest": str(self.dir / "manifest.json"), "force": False, "confirmed": True,
                                     "profile": "preview"})())
        finally:
            h3mac.ENGINE, h3mac.PY, h3mac.check, h3mac.run_image_job = saved
        res = json.loads((self.dir / "out" / "results.json").read_text(encoding="utf-8"))
        return res, single, engine

    def test_consecutive_pictures_run_in_one_engine_process(self):
        jobs = [self.job(size="1K"), self.job(id="img02", size="1K", seed=6),
                self.job(id="edit01", size="1K", inputs=["cat.png"], prompt="Make @圖片1 a watercolor.")]
        res, single, engine = self.run_with_fake_engine(jobs)
        self.assertEqual(single, [])  # no picture went through the one-picture runner
        self.assertEqual([res[k]["status"] for k in ("img01", "img02", "edit01")], ["done"] * 3)
        for n, k in enumerate(("img01", "img02", "edit01")):
            self.assertEqual(h3mac.image_size(self.dir / "out" / f"{k}.png"), (1024, 1024 if k != "edit01" else 768))
            self.assertEqual(res[k]["batch"]["with"], ["img01", "img02", "edit01"])
            self.assertEqual(res[k]["timings"], {"total": 1.5 + n})
        # each picture's time is the engine's own; the first also carries what no picture covers, so they add up
        self.assertEqual([res[k]["seconds_used"] for k in ("img02", "edit01")], [2.5, 3.5])
        process = res["img01"]["batch"]["process_seconds"]
        self.assertAlmostEqual(sum(res[k]["seconds_used"] for k in ("img01", "img02", "edit01")), max(process, 7.5),
                               delta=0.15)
        argv = json.loads((engine / "scripts" / "argv.json").read_text())
        self.assertIn("--batch", argv)
        self.assertNotIn("--prompt-file", argv)  # prompts go through the batch file, never argv
        items = json.loads(Path(argv[argv.index("--batch") + 1]).read_text())
        self.assertEqual([i["seed"] for i in items], [5, 6, 5])
        self.assertEqual(len(items[2]["images"]), 1)

    def test_a_failing_batch_keeps_the_pictures_already_made(self):
        jobs = [self.job(size="1K"), self.job(id="img02", size="1K", seed=6)]
        res, _, _ = self.run_with_fake_engine(jobs, fail_after=1)
        self.assertEqual(res["img01"]["status"], "done")
        self.assertEqual(res["img02"]["status"], "error")
        self.assertIn("引擎結束碼 3", res["img02"]["error"])
        self.assertIn("img02", h3mac.RUN_STATE["failed"] | {"img02"})

    def test_a_picture_waiting_on_another_is_not_batched_with_it(self):
        jobs = [self.job(size="1K"), self.job(id="edit01", size="1K", inputs=["@img01"], prompt="Make it night."),
                self.job(id="img02", size="1K", seed=6)]
        res, single, engine = self.run_with_fake_engine(jobs)
        self.assertEqual(single, ["img01"])  # alone: edit01 waits for it
        self.assertEqual([res[k]["status"] for k in ("img01", "edit01", "img02")], ["done"] * 3)
        self.assertEqual(res["edit01"]["batch"]["with"], ["edit01", "img02"])  # planned once img01 existed

    def test_an_image_batch_runs_the_image_engine_and_records_the_picture(self):
        (self.dir / "manifest.json").write_text(json.dumps({"jobs": [self.job()]}), encoding="utf-8")
        calls = []

        def fake_run_image_job(j, plan, work, out_dir, t_batch, lock_fd=None):
            calls.append(plan)
            shutil.copy(self.dir / "cat.png", out_dir / f"{j['id']}.png")
            return {"type": "image", "status": "done", "file": f"{j['id']}.png", "seconds_used": 1.0}

        saved = (h3mac.run_image_job, h3mac.check)
        h3mac.run_image_job, h3mac.check = fake_run_image_job, lambda *a, **k: True
        try:
            h3mac.run(type("A", (), {"manifest": str(self.dir / "manifest.json"), "force": False, "confirmed": False,
                                     "profile": "preview"})())
        finally:
            h3mac.run_image_job, h3mac.check = saved
        res = json.loads((self.dir / "out" / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(res["img01"]["status"], "done")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["task"], "T2I")


class FastWeightsSetup(unittest.TestCase):
    """setup's step for the two weights of the fast path: no network, no engine, a temporary models folder."""

    def setUp(self):
        self.t = Path(tempfile.mkdtemp(prefix="h3mac-fastw-"))
        self.said, self.ran = [], []
        self.lora_bytes, self.block = b"lora", b"block"
        manifest = self.t / "fl2va.sha256"
        manifest.write_text("".join(f"{hashlib.sha256(self.block).hexdigest()}  block_{i:03d}.safetensors\n" for i in range(3)))
        self.p = [mock.patch.object(h3mac, k, v) for k, v in dict(
            MODELS=self.t, FAST_W8A8_MANIFEST=manifest, FAST_LORA_SHA256=hashlib.sha256(b"lora").hexdigest(),
            say=self.said.append, licence=lambda **k: self.ran.append("licence"), sh=self.sh).items()]
        self.p.append(mock.patch.object(h3mac.shutil, "disk_usage", lambda p: mock.Mock(free=self.free)))
        self.free, self.fail, self.damage = 110e9, set(), False
        for p in self.p:
            p.start()
            self.addCleanup(p.stop)
        self.store, self.lora = self.t / h3mac.FAST_W8A8, self.t / h3mac.FAST_LORA

    def sh(self, cmd, **kw):
        cmd = [str(c) for c in cmd]
        what = "convert" if any(c.endswith("convert_int8_w8a8.py") for c in cmd) else "download"
        self.ran.append(what)
        if what == "download":
            if what in self.fail:
                raise subprocess.CalledProcessError(1, cmd)
            self.assertEqual(cmd[cmd.index("--revision") + 1], h3mac.FAST_LORA_ASSET[2])
            d = Path(cmd[cmd.index("--local-dir") + 1])
            d.mkdir(parents=True)
            (d / "lora_model_0.safetensors").write_bytes(self.lora_bytes)
            return
        out = Path(cmd[cmd.index("--out") + 1])
        self.assertFalse(self.store == out, "never converts into the name that jobs look for")
        out.mkdir()
        for i in range(3):
            (out / f"block_{i:03d}.safetensors").write_bytes(self.block)
            if what in self.fail:
                raise subprocess.CalledProcessError(1, cmd)
        wrote = {str(i): {"file": f"block_{i:03d}.safetensors", "sha256": hashlib.sha256(self.block).hexdigest()} for i in range(3)}
        (out / "w8a8_manifest.json").write_text(json.dumps({"blocks": wrote}))
        if self.damage:
            (out / "block_001.safetensors").write_bytes(b"damaged after it was written")

    def test_makes_both_and_then_does_nothing(self):
        h3mac.build_fast_weights()
        self.assertEqual(self.ran, ["licence", "download", "convert"])
        self.assertTrue(h3mac.fast_path_ready())
        self.assertEqual(h3mac.fast_w8a8_missing(), [])
        self.ran.clear()
        h3mac.build_fast_weights()
        self.assertEqual(self.ran, [])
        self.assertEqual(sorted(p.name for p in self.t.iterdir()), sorted(["fl2va.sha256", h3mac.FAST_W8A8, "pdmd"]))

    def test_a_failed_conversion_or_a_damaged_block_leaves_no_store(self):
        self.fail = {"convert"}
        h3mac.build_fast_weights()
        self.fail, self.damage = set(), True
        h3mac.build_fast_weights()
        self.assertFalse(self.store.exists() or self.store.with_name(self.store.name + ".part").exists())
        self.assertFalse(h3mac.int8_ready())
        self.assertIn("block_001.safetensors", " ".join(self.said))

    def test_a_chip_that_rounds_differently_keeps_its_store_with_a_warning(self):
        self.block = b"other"  # every block differs from the list, and is as the converter wrote it
        h3mac.build_fast_weights()
        self.assertTrue(h3mac.int8_ready())
        self.assertIn("3 個區塊檔和 fl2va.sha256 的 sha256 不同", " ".join(self.said))

    def test_a_half_store_is_made_again(self):
        self.store.mkdir()
        (self.store / "block_000.safetensors").write_bytes(self.block)
        self.assertEqual(len(h3mac.fast_w8a8_missing()), 3)
        h3mac.build_fast_weights()
        self.assertEqual(h3mac.fast_w8a8_missing(), [])

    def test_a_link_or_a_file_in_the_stores_place_is_replaced(self):
        half = self.t / "elsewhere"
        half.mkdir()
        (half / "block_000.safetensors").write_bytes(self.block)
        for make in (lambda: self.store.symlink_to(half), lambda: self.store.write_text("x")):
            make()
            h3mac.build_fast_weights()
            self.assertEqual(h3mac.fast_w8a8_missing(), [])
            self.assertFalse(self.store.is_symlink())
            shutil.rmtree(self.store)
        self.assertTrue((half / "block_000.safetensors").is_file(), "the link's target stays")

    def test_a_wrong_or_failed_lora_is_not_kept_and_does_not_stop_setup(self):
        self.lora_bytes = b"not the lora"
        h3mac.build_fast_weights()
        self.assertFalse(self.lora.exists())
        self.assertTrue(h3mac.int8_ready() and not h3mac.fast_path_ready())
        self.fail = {"download"}
        self.ran.clear()
        h3mac.build_fast_weights()
        self.assertEqual(self.ran, ["licence", "download", "download"])

    def test_too_little_disk_skips_the_conversion(self):
        self.free = 60e9  # enough for the store, not for the reference model that setup downloads next
        h3mac.build_fast_weights()
        self.assertEqual(self.ran, ["licence", "download"])
        self.assertIn("60 GB", " ".join(self.said))
        (self.t / "ref").mkdir()
        (self.t / "ref" / "config.json").write_text("{}")
        (self.t / "ref" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "1.safetensors"}}))
        with mock.patch.object(h3mac, "REF_TRANSFORMER", self.t / "ref"):
            h3mac.build_fast_weights()
            self.assertFalse(h3mac.int8_ready(), "an interrupted download still needs its space")
            (self.t / "ref" / "1.safetensors").write_text("x")
            self.free = 20e9
            h3mac.build_fast_weights()
            self.assertFalse(h3mac.int8_ready())
            self.free = 60e9
            h3mac.build_fast_weights()
            self.assertTrue(h3mac.int8_ready())

    def test_the_shipped_list_names_the_50_blocks(self):
        for p in self.p:
            p.stop()
        try:
            names = list(h3mac.read_manifest(h3mac.MAC / "fl2va-w8a8.sha256"))
            self.assertEqual(names, [f"block_{i:03d}.safetensors" for i in range(50)])
        finally:
            for p in self.p:
                p.start()




FAKE_WORKER = r'''
import json, os, sys, wave
# stands in for engine scripts/generate_worker.py: one request per line, a 3 s WAV at --output, a log, a reply
for n, line in enumerate(sys.stdin, 1):
    req = json.loads(line)
    a = req["argv"]
    out, seed = a[a.index("--output") + 1], int(a[a.index("--seed") + 1])
    with open(req["log"], "w") as log:
        log.write(f"pid {os.getpid()} request {n} refs {[a[i + 1] for i, x in enumerate(a) if x == '--ref-audio']}\n")
        log.write("  step 4/4  0.1s  eta 0.0 min\n")
        if seed == 666:
            sys.exit(3)                      # the worker dies in the middle of this line
        with wave.open(out, "wb") as w:
            w.setnchannels(2), w.setsampwidth(2), w.setframerate(32000)
            frames = bytearray()
            for i in range(32000 * 3):
                v = 8000 if (i // 40) % 2 and i > 16000 else 0   # 0.5 s quiet, then a 400 Hz square
                frames += int(v).to_bytes(2, "little", signed=True) * 2
            w.writeframes(bytes(frames))
        log.write("        123456789  peak memory footprint\n")
    print(json.dumps({"n": n, "rc": 0, "seconds": 0.1, "peak_bytes": 123456789}), flush=True)
'''


@unittest.skipUnless(h3mac.ffmpeg_exe(), "no ffmpeg on this machine")
class Worker(unittest.TestCase):
    """Two or more tts jobs in a row share one engine process; a one-line job keeps the single-run path."""

    def setUp(self):
        import h3mac_audio
        self.A = h3mac_audio
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-worker-")).resolve()
        eng = self.dir / "engine"
        (eng / "scripts").mkdir(parents=True)
        (eng / "scripts" / "generate_worker.py").write_text(FAKE_WORKER, encoding="utf-8")
        self.saved = {k: getattr(h3mac, k) for k in ("PY", "ENGINE", "ref_ready", "tw2s_batch", "check",
                                                    "tts_q4_ready", "total_memory_gb", "run_job")}
        h3mac.PY, h3mac.ENGINE = Path(sys.executable), eng
        h3mac.ref_ready = h3mac.tts_q4_ready = h3mac.check = lambda *a, **k: True
        h3mac.tw2s_batch = lambda texts: list(texts)
        h3mac.total_memory_gb = lambda: 24
        self.single = []
        h3mac.run_job = lambda j, *a, **k: self.single.append(j["id"]) or {"type": j["type"], "status": "done",
                                                                          "file": j["id"], "seconds_used": 0}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(h3mac, k, v)
        shutil.rmtree(self.dir)

    def run_manifest(self, jobs):
        import argparse
        (self.dir / "manifest.json").write_text(json.dumps({"jobs": jobs}, ensure_ascii=False), encoding="utf-8")
        h3mac.run(argparse.Namespace(manifest=str(self.dir / "manifest.json"), confirmed=True, force=True,
                                     profile="preview"))
        return json.loads((self.dir / "out" / "results.json").read_text(encoding="utf-8"))

    @staticmethod
    def line(jid, seed=5, **kw):
        return dict({"id": jid, "type": "tts", "seed": seed, "prompt": TTS_PROMPT}, **kw)

    def test_lines_in_a_row_share_one_process_and_chain_voices(self):
        res = self.run_manifest([self.line("line01"), self.line("line02", voices=["@line01"]), self.line("line03")])
        self.assertEqual([res[k]["status"] for k in ("line01", "line02", "line03")], ["done"] * 3)
        logs = {k: (self.dir / ".h3mac" / f"{k}.log").read_text(encoding="utf-8") for k in res}
        pids = {log.split()[1] for log in logs.values()}
        self.assertEqual(len(pids), 1, logs)                                   # one engine process for the three
        self.assertIn(str((self.dir / "out" / "line01.wav").resolve()), logs["line02"])  # the cut line01 as voice
        self.assertEqual(res["line02"]["peak_memory_gb"], 0.12)
        self.assertEqual(res["line03"]["engine_process"], "worker line 3")
        cmd = json.loads((self.dir / ".h3mac" / "line01.cmd.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(cmd[3]).name, "generate.py")                     # what a single run executes
        self.assertEqual(cmd[4:], self.A.TTSWorker(h3mac).argv(h3mac.plan_job(self.line("line01"), "preview",
                                                                             base=self.dir),
                                                              self.dir / ".h3mac" / "line01.wav"))
        self.assertEqual(self.single, [])

    def test_a_line_that_kills_the_worker_does_not_take_the_next_ones(self):
        res = self.run_manifest([self.line("a"), self.line("b", seed=666), self.line("c"), self.line("d")])
        self.assertEqual([res[k]["status"] for k in "abcd"], ["done", "error", "done", "done"])
        pid = lambda k: (self.dir / ".h3mac" / f"{k}.log").read_text(encoding="utf-8").split()[1]  # noqa: E731
        self.assertNotEqual(pid("a"), pid("c"))                                # a new worker for the rest
        self.assertEqual(pid("c"), pid("d"))

    def test_one_line_or_a_line_before_a_video_runs_alone(self):
        self.run_manifest([self.line("solo")])
        self.assertEqual(self.single, ["solo"])
        self.single.clear()
        self.run_manifest([self.line("x"), text_job(id="vid")])
        self.assertEqual(self.single, ["x", "vid"])

    def test_each_request_is_exactly_the_single_run_argv(self):
        w = self.A.TTSWorker(h3mac)
        plan = h3mac.plan_job(self.line("l"), "preview", base=self.dir)
        for total in (24, 256):          # the text encoder is never kept (measured no faster), on any Mac
            h3mac.total_memory_gb = lambda: total
            self.assertFalse(w.keep_text_encoder())
            self.assertEqual(w.argv(plan, self.dir / "l.wav"), h3mac.engine_cmd(plan, self.dir / "l.wav", None)[2:])


class RefW8A8(unittest.TestCase):
    """H3MAC_REF_W8A8=1 with the store present adds the W8A8 projections to Ref2VA jobs; off, nothing changes."""

    def setUp(self):
        import h3mac_audio
        self.A = h3mac_audio
        self.models = Path(tempfile.mkdtemp(prefix="h3mac-models-"))
        self.saved = {k: getattr(h3mac, k) for k in ("MODELS", "ref_ready", "tts_q4_ready", "tw2s_batch",
                                                    "total_memory_gb")}
        self.env = os.environ.pop("H3MAC_REF_W8A8", None)
        h3mac.MODELS = self.models
        h3mac.ref_ready = h3mac.tts_q4_ready = lambda: True
        h3mac.tw2s_batch = lambda texts: list(texts)
        store = self.models / self.A.REF_W8A8_NAME
        store.mkdir()
        (store / "w8a8_manifest.json").write_text("{}")
        for rel in h3mac.read_manifest(self.A.ref_w8a8_manifest(h3mac)):
            (store / rel).write_bytes(b"")
        self.dir = Path(tempfile.mkdtemp(prefix="h3mac-w8-"))
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=3.4",
                        str(self.dir / "rec.wav")], check=True)
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=1",
                        "-frames:v", "1", str(self.dir / "face.png")], check=True)
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=96x160:rate=24:duration=2",
                        "-pix_fmt", "yuv420p", str(self.dir / "clip.mp4")], check=True)

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(h3mac, k, v)
        os.environ.pop("H3MAC_REF_W8A8", None)
        if self.env is not None:
            os.environ["H3MAC_REF_W8A8"] = self.env
        shutil.rmtree(self.models), shutil.rmtree(self.dir)

    def cmds(self, total):
        h3mac.total_memory_gb = lambda: total
        ref = h3mac.plan_job({"id": "r", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P",
                              "seed": 1, "inputs": ["face.png"], "prompt": "@圖片1 waves."}, "preview", base=self.dir)
        drive = h3mac.plan_job({"id": "d", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P",
                                "seed": 1, "inputs": ["face.png"], "drive_audio": "rec.wav",
                                "prompt": "@圖片1 sings @音訊1."}, "preview", base=self.dir)
        tts = h3mac.plan_job({"id": "t", "type": "tts", "seed": 1, "prompt": TTS_PROMPT}, "preview", base=self.dir)
        return [h3mac.engine_cmd(p, Path("/x/o"), Path("/x/p.json")) for p in (ref, drive, tts)]

    def test_on_by_default_when_the_store_is_there_off_with_the_switch(self):
        os.environ["H3MAC_REF_W8A8"] = "0"
        off = self.cmds(256)
        self.assertTrue(all("--w8a8-weights" not in c for c in off))
        os.environ.pop("H3MAC_REF_W8A8")
        ref, drive, tts = self.cmds(256)
        store = str(self.models / self.A.REF_W8A8_NAME)
        for c in (ref, drive, tts):
            self.assertEqual(c[c.index("--w8a8-weights") + 1], store)
            self.assertIn("--w8a8-prefetch", c)
        # a plain ref job: the store added, its blocks kept, and with them the buffer cache of this 10 s clip
        self.assertEqual(without(ref[:ref.index("--w8a8-weights")], "--dit-resident-gb", "--sdpa-serial-heads", "--memory-limit-gb",
                                 "--dit-cache-mb"),
                         without(off[0], "--memory-limit-gb", "--dit-cache-mb"))
        self.assertEqual(ref[ref.index("--dit-resident-gb") + 1], "24")
        self.assertEqual(ref[ref.index("--memory-limit-gb") + 1], str(h3mac.BIG_CACHE_LIMIT_GB))   # 10 s: the large cache
        self.assertEqual(drive[drive.index("--dit-resident-gb") + 1], "24")
        self.assertEqual(drive[drive.index("--memory-limit-gb") + 1], "32")
        self.assertEqual(tts[tts.index("--transformer") + 1], str(h3mac.REF_TRANSFORMER))   # not the 4-bit DiT
        self.assertEqual(tts[tts.index("--dit-resident-gb") + 1], "24")
        self.assertEqual(tts.count("--dit-resident-gb"), 1)

    def test_a_big_mac_keeps_the_blocks_of_a_reference_clip(self):
        def ref(total, **kw):
            h3mac.total_memory_gb = lambda: total
            job = dict({"id": "r", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "720P", "seed": 1,
                        "seconds": 5, "inputs": ["face.png"], "prompt": "@圖片1 waves."}, **kw)
            return h3mac.engine_cmd(h3mac.plan_job(job, "preview", base=self.dir), Path("/x/o"), Path("/x/p.json"))
        drive = {"drive_audio": "rec.wav", "prompt": "@圖片1 sings @音訊1.", "resolution": "480P"}
        for chip, one_call in (("Apple M5 Ultra", True), ("Apple M3 Ultra", False), ("Apple M5 Max", False)):
            with unittest.mock.patch.object(h3mac, "chip_name", lambda: chip):
                for cmd, big in ((ref(256), True), (ref(256, resolution="480P"), False), (ref(256, **drive), False),
                                 (ref(256, **dict(drive, resolution="720P")), True)):
                    self.assertEqual(cmd[cmd.index("--memory-limit-gb") + 1], str(h3mac.BIG_CACHE_LIMIT_GB if big else 32))
                    self.assertEqual(cmd[cmd.index("--dit-cache-mb") + 1], str(h3mac.BIG_CACHE_MB if big else 6144))
                    self.assertEqual(cmd[cmd.index("--dit-resident-gb") + 1], "24")
                    self.assertEqual(cmd.count("--dit-resident-gb"), 1)
                    self.assertEqual(cmd.count("--sdpa-serial-heads"), int(one_call))
                    if one_call:
                        self.assertEqual(cmd[cmd.index("--sdpa-serial-heads") + 1], "0")
            with unittest.mock.patch.dict(os.environ, H3MAC_REF_W8A8="0"):       # its blocks are not kept, the cache is there
                self.assertEqual(ref(256)[ref(256).index("--memory-limit-gb") + 1], str(h3mac.BIG_CACHE_LIMIT_GB))
        with unittest.mock.patch.object(h3mac, "chip_name", lambda: "Apple M5 Ultra"):
            long = ref(256, seconds=10)                                          # above the measured size
            self.assertIn("--dit-resident-gb", long)
            self.assertNotIn("--sdpa-serial-heads", long)
            self.assertIn("--dit-resident-gb", ref(128))
            video = dict(inputs=["clip.mp4"], prompt="@影片1 again.")
            walk = dict(resolution="480P", aspect="auto", extend="clip.mp4", inputs=[], prompt="She walks on.")
            sung = dict(drive, inputs=["clip.mp4"], prompt="@影片1 sings @音訊1.")
            for kw in (video, walk, sung):                                       # a reference video, an extension: the same
                self.assertIn("--dit-resident-gb", ref(256, **kw))
            for kw in (dict(video, resolution="480P"), walk, dict(sung, resolution="480P")):
                cmd = ref(256, **kw)
                self.assertIn("--sdpa-serial-heads", cmd)                        # few enough rows for one call
                self.assertIn("--dit-cache-mb", cmd)                             # and for the buffer cache on this Mac
            self.assertNotIn("--dit-cache-mb", ref(24, **walk))                  # over DIT_CACHE_MAX_ROWS
            same = [ref(24), ref(None), ref(127), ref(24, **drive), ref(24, **video), ref(24, **walk)]   # not the memory
            with unittest.mock.patch.dict(os.environ, H3MAC_REF_W8A8="0"):       # the BF16 DiT: not measured
                same.append(ref(256, resolution="480P"))
            with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):      # off: the commands of before
                same += [ref(256), ref(256, **dict(drive, resolution="720P"))]
                self.assertNotIn("--sdpa-serial-heads", ref(256, **drive))
            for cmd in same:
                self.assertNotIn("--dit-resident-gb", cmd)
                self.assertNotIn("--sdpa-serial-heads", cmd)
                self.assertNotIn(cmd[cmd.index("--memory-limit-gb") + 1], ("32", str(h3mac.BIG_CACHE_LIMIT_GB)))

    def test_a_long_720p_lip_sync_clip_is_above_the_measured_size(self):
        """10 s of recording at 720P: more rows than one attention call was measured at, so one head per call; the pictures
        are rows too."""
        h3mac.total_memory_gb = lambda: 256
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=10",
                        str(self.dir / "ten.wav")], check=True)

        def plan(**kw):
            return h3mac.plan_job(dict({"id": "d", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "720P",
                                        "seed": 1, "inputs": ["face.png"], "drive_audio": "ten.wav",
                                        "prompt": "@圖片1 sings @音訊1."}, **kw), "preview", base=self.dir)
        with unittest.mock.patch.object(h3mac, "chip_name", lambda: "Apple M5 Ultra"):
            long, short = plan(), plan(drive_audio="rec.wav")
            self.assertEqual((long["kind"], long["seconds"]), ("drive", 10))
            self.assertGreater(long["dit_rows"], h3mac.REF_ONE_CALL_MAX_ROWS)
            self.assertLessEqual(short["dit_rows"], h3mac.REF_ONE_CALL_MAX_ROWS)
            for p, one_call in ((long, False), (short, True)):
                cmd = h3mac.engine_cmd(p, Path("/x/o"), Path("/x/p.json"))
                self.assertIn("--dit-resident-gb", cmd)                          # its blocks stay loaded either way
                self.assertEqual("--sdpa-serial-heads" in cmd, one_call)
        for name in ("two.png", "three.png"):
            shutil.copy(self.dir / "face.png", self.dir / name)
        rows = [plan(inputs=names, prompt=prompt)["dit_rows"] for names, prompt in (
            ([], "A singer sings @音訊1."), (["face.png"], "@圖片1 sings @音訊1."),
            (["face.png", "two.png", "three.png"], "@圖片1, @圖片2 and @圖片3 sing @音訊1."))]
        picture = rows[1] - rows[0]
        self.assertGreater(picture, 0)
        self.assertGreater(rows[2] - rows[1], picture)                           # two more pictures
        video = plan(inputs=["clip.mp4"], prompt="@影片1 sings @音訊1.", drive_audio="rec.wav", resolution="480P")
        alone = plan(inputs=[], prompt="A singer sings @音訊1.", drive_audio="rec.wav", resolution="480P")
        self.assertEqual(video["dit_rows"] - alone["dit_rows"], h3mac.ref_video_rows(96, 160, 2.0, False, 480, 864,
                                                                                     video["seconds"]))

    def test_a_clip_that_waits_for_a_picture_is_estimated_like_the_finished_plan(self):
        """A reference video or a recording that is on disk already is counted before the picture is."""
        h3mac.total_memory_gb = lambda: 24
        shutil.copy(self.dir / "face.png", self.dir / "a.png")
        base = {"id": "b", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P", "seed": 1}
        for kw in (dict(inputs=["@a", "clip.mp4"], prompt="@圖片1 does what @影片1 shows.", seconds=5),
                   dict(inputs=["@a"], drive_audio="rec.wav", prompt="@圖片1 sings @音訊1.")):
            before = h3mac.plan_job(dict(base, **kw), "preview", base=self.dir, batch_ids=["a", "b"])
            after = h3mac.plan_job(dict(base, **dict(kw, inputs=["a.png", *kw["inputs"][1:]])), "preview", base=self.dir)
            self.assertTrue(before["deferred"])
            self.assertEqual(before["seconds"], after["seconds"])
            self.assertAlmostEqual(before["estimate_s"], after["estimate_s"], delta=0.1 * after["estimate_s"])
            with unittest.mock.patch.object(h3mac, "int8_ready", lambda: False):
                again = h3mac.plan_job(dict(base, **dict(kw, inputs=["a.png", *kw["inputs"][1:]])), "preview", base=self.dir)
            self.assertEqual(again["estimate_s"], after["estimate_s"])

    def test_a_waiting_clip_that_will_be_too_large_says_so_before_the_batch_starts(self):
        for name, src in (("song.wav", "sine=frequency=220:duration=15"), ("six.mp4", "testsrc=size=480x864:rate=24:duration=6")):
            subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", src, *(["-pix_fmt", "yuv420p"] if name == "six.mp4" else []),
                            str(self.dir / name)], check=True)
        sung = dict(drive_audio="song.wav", prompt="@圖片1 sings @音訊1 like @影片1.")
        for total, kw, warned in (
                (24, sung, True), (256, sung, False), (24, dict(sung, seconds=5), False),
                (24, dict(sung, drive_audio="@line"), False),                    # its length is not known yet
                (24, dict(prompt="@圖片1 does what @影片1 shows.", seconds=5), False),
                (24, dict(prompt="@圖片1 does what @影片1 shows.", seconds=5, resolution="720P"), True)):
            h3mac.total_memory_gb = lambda: total
            p = h3mac.plan_job(dict({"id": "b", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P", "seed": 1,
                                     "inputs": ["@a", "six.mp4"]}, **kw), "preview", base=self.dir, batch_ids=["a", "b", "line"])
            with self.subTest(total=total, **kw):
                self.assertTrue(p.get("deferred"), p)
                self.assertEqual(any("可能會跳過" in w for w in p["warnings"]), warned)
                said = h3mac.waiting_warnings([{"id": "b"}], {"b": p})
                self.assertEqual([line.startswith("⚠️ b：") for line in said], [True] * int(warned))
        # a run prints it before it asks for the confirmation, and starts nothing
        jobs = [dict(id=i, type="video", mode="ref", aspect="9:16", resolution="720P", seed=1, seconds=5, inputs=[pic, "six.mp4"],
                     prompt="@圖片1 does what @影片1 shows.") for i, pic in (("b", "@a"), ("c", "@a"))]
        jobs.insert(0, dict(id="a", type="image", size="1K", aspect="9:16", prompt="a woman"))
        (self.dir / "manifest.json").write_text(json.dumps({"jobs": jobs}, ensure_ascii=False), encoding="utf-8")
        h3mac.total_memory_gb = lambda: 24
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit), \
                unittest.mock.patch.object(sys, "argv", ["h3mac.py", "run", str(self.dir / "manifest.json")]):
            h3mac.main()
        self.assertEqual(out.getvalue().count("輪到這一段時可能會跳過"), 2)

    def test_an_extension_of_a_clip_of_the_same_batch_is_estimated_like_the_finished_plan(self):
        h3mac.total_memory_gb = lambda: 24
        job = {"id": "b", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P", "seed": 1, "seconds": 5,
               "extend": "a", "inputs": ["face.png"], "prompt": "@圖片1 walks on."}
        before = h3mac.plan_job(job, "preview", base=self.dir, batch_ids=["a", "b"])
        self.assertTrue(before["deferred"])
        after = h3mac.plan_job(dict(job, extend="clip.mp4", aspect="9:16"), "preview", base=self.dir)
        self.assertAlmostEqual(before["estimate_s"], after["estimate_s"], delta=0.25 * after["estimate_s"])
        with unittest.mock.patch.object(h3mac, "int8_ready", lambda: False):    # its decode is the exact one: no other store
            again = h3mac.plan_job(dict(job, extend="clip.mp4"), "preview", base=self.dir)
        self.assertEqual(again["estimate_s"], after["estimate_s"])

    def test_a_clip_with_a_reference_video_has_a_row_limit_for_this_mac(self):
        """Also with a locked recording: more rows than the Mac was measured at is a skip that names the rows and the time."""
        ff = [h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i"]
        subprocess.run(ff + ["sine=frequency=220:duration=15", str(self.dir / "song.wav")], check=True)
        subprocess.run(ff + ["testsrc=size=480x864:rate=24:duration=6", "-pix_fmt", "yuv420p", str(self.dir / "six.mp4")],
                       check=True)
        shutil.copy(self.dir / "six.mp4", self.dir / "two.mp4")
        one = dict(inputs=["six.mp4"], prompt="@影片1 again.", seconds=5)
        two = dict(inputs=["six.mp4", "two.mp4"], prompt="@影片1, then @影片2.", seconds=5)
        sung = dict(drive_audio="song.wav", seconds=5)

        def plan(total, **kw):
            h3mac.total_memory_gb = lambda: total
            return h3mac.plan_job(dict({"id": "v", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P",
                                        "seed": 1}, **kw), "preview", base=self.dir)
        both = dict(sung, inputs=two["inputs"], prompt="@影片1 and @影片2 sing @音訊1.")
        for total, kw, runs in (
                (24, one, True), (24, two, False), (256, two, True), (24, dict(one, resolution="720P"), False),
                (256, dict(one, resolution="720P"), True), (24, dict(sung, inputs=["six.mp4"], prompt="@影片1 sings @音訊1."), True),
                (24, both, False), (256, both, True), (24, dict(both, seconds=15, resolution="720P"), False),
                (256, dict(both, seconds=15, resolution="720P"), False)):
            with self.subTest(total=total, **kw):
                why = plan(total, **kw).get("skip")
                if runs:
                    self.assertIsNone(why)
                    continue
                limit = h3mac.REF_VIDEO_MAX_ROWS if total == 24 else h3mac.REF_VIDEO_MAX_ROWS_BIG
                self.assertIn(f"上限（{limit:,} 列）", why)
                self.assertIn("分鐘", why)
                self.assertEqual("GB" in why, total == 24)                       # the estimate is of streamed blocks
        sung = dict(both, seconds=10, drive_audio="song.wav", inputs=["six.mp4"], prompt="@影片1 sings @音訊1.")
        self.assertIn("skip", plan(24, **sung))
        for off in ({"H3MAC_FAST_PATH": "0"}, {"H3MAC_REF_W8A8": "0"}):          # the memory decides, not the switches
            with unittest.mock.patch.dict(os.environ, off):
                self.assertNotIn("skip", plan(256, **sung))
        # a recording alone has no such limit
        self.assertNotIn("skip", plan(24, drive_audio="song.wav", seconds=15, resolution="720P", inputs=["face.png"],
                                      prompt="@圖片1 sings @音訊1."))

    def test_a_lip_sync_clip_takes_the_6_gb_cache_only_up_to_the_measured_size(self):
        subprocess.run([h3mac.ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=10",
                        str(self.dir / "ten.wav")], check=True)
        big = str(h3mac.BIG_CACHE_MB)
        for total, size, sound, cached in ((24, "480P", "rec.wav", "6144"), (24, "720P", "ten.wav", "6144"),
                                           (256, "480P", "rec.wav", "6144"), (256, "720P", "rec.wav", big), (256, "720P", "ten.wav", big)):
            with self.subTest(total=total, size=size, sound=sound):
                h3mac.total_memory_gb = lambda: total
                p = h3mac.plan_job({"id": "d", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": size, "seed": 1,
                                    "inputs": ["face.png"], "drive_audio": sound, "prompt": "@圖片1 sings @音訊1."}, "preview",
                                   base=self.dir)
                cmd = h3mac.engine_cmd(p, Path("/x/o"), Path("/x/p.json"))
                self.assertEqual(cmd[cmd.index("--dit-cache-mb") + 1], cached)
                self.assertIn("--lora-fused-swiglu", cmd)                        # the other switches at every size
                with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):  # off: as before, at every size
                    q = h3mac.plan_job({"id": "d", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": size,
                                        "seed": 1, "inputs": ["face.png"], "drive_audio": sound,
                                        "prompt": "@圖片1 sings @音訊1."}, "preview", base=self.dir)
                    self.assertIn(" ".join(h3mac.DRIVE_SAME_OUTPUT), " ".join(h3mac.engine_cmd(q, Path("/x/o"), Path("/x/p.json"))))

    def test_the_video_encoder_switches(self):
        """--video-vae-encode-cache-mb for every clip that encodes something on a Mac with the memory; --video-vae-encode-matmul
        for the ones that encode frames of a video on every Mac, with a small cache on the others. Only with an engine that
        knows them, not with H3MAC_FAST_PATH=0, not for a clip without pictures or videos, nor for a voice line."""
        cache, matmul, saved = h3mac.ENCODE_CACHE[0], h3mac.ENCODE_MATMUL[0], h3mac.ENGINE
        pictures = {"pictures": dict(inputs=["face.png"], prompt="@圖片1 waves."),
                    "drive": dict(inputs=["face.png"], drive_audio="rec.wav", prompt="@圖片1 sings @音訊1."),
                    "frames": dict(mode="frames", inputs=[], first="face.png", prompt="a fox")}
        videos = {"video": dict(inputs=["clip.mp4"], prompt="@影片1 again."),
                  "extend": dict(aspect="auto", extend="clip.mp4", inputs=[], prompt="She walks on."),
                  "drive + video": dict(inputs=["clip.mp4"], drive_audio="rec.wav", prompt="@影片1 sings @音訊1.")}
        none = {"text": dict(mode="text", inputs=[], prompt="a fox"), "sung": dict(inputs=[], drive_audio="rec.wav", prompt="A singer sings @音訊1."),
                "line": dict(type="tts", inputs=[], prompt=TTS_PROMPT)}

        def command(total, kw, engine, **more):
            h3mac.total_memory_gb = lambda: total
            h3mac.ENGINE = FastPath.engine_with(self.dir, engine)
            job = dict({"id": "r", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P", "seed": 1}, **kw)
            plan = h3mac.plan_job(job, "preview", base=self.dir)
            self.assertNotIn("skip", plan, plan.get("skip"))
            cmd = [str(c) for c in h3mac.engine_cmd(dict(plan, **more), Path("/x/o"), Path("/x/p.json"))]
            return cmd[:-2] if cmd[-2:] == ["--dit-cache-mb", str(h3mac.BIG_CACHE_MB)] else cmd     # big_cache comes last
        try:
            for total, big in ((256, True), (128, True), (96, False), (24, False), (None, False)):
                for name, kw in {**pictures, **videos, **none}.items():
                    with self.subTest(total=total, job=name):
                        before = command(total, kw, "")
                        kept = h3mac.ENCODE_CACHE if big and name not in none else []
                        self.assertEqual(command(total, kw, cache), before + kept)
                        fast = h3mac.ENCODE_MATMUL if name in videos else []
                        self.assertEqual(command(total, kw, matmul), before + fast)
                        small = [] if big or not fast else h3mac.ENCODE_CACHE_SMALL
                        self.assertEqual(command(total, kw, f"{cache} {matmul}"), before + (kept or small) + fast)
                        with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):
                            self.assertFalse({cache, matmul} & set(command(total, kw, f"{cache} {matmul}")))
            # an extension from the saved latent encodes no frames
            self.assertNotIn(matmul, command(24, videos["extend"], f"{cache} {matmul}", hold_tail="/x/tail.safetensors"))
        finally:
            h3mac.ENGINE = saved

    def test_clips_with_a_video_take_the_int8_decoder_with_the_exact_tiles(self):
        """Reference videos, extensions and clips above the 480P area: the int8 decoder, but not the fast path's tighter tiles."""
        tiles = {"--video-vae-decode-overlap", "--video-vae-tight-tiles"}
        for kw, tight in ((dict(inputs=["clip.mp4"], prompt="@影片1 again."), False),
                          (dict(aspect="auto", extend="clip.mp4", inputs=[], prompt="She walks on."), False),
                          (dict(inputs=["face.png"], prompt="@圖片1 waves.", resolution="720P"), False),
                          (dict(inputs=["face.png"], prompt="@圖片1 waves."), True)):
            with self.subTest(job=kw), unittest.mock.patch.object(h3mac, "int8_ready", lambda: True):
                job = dict({"id": "r", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P", "seed": 1}, **kw)

                def command():
                    return [str(c) for c in h3mac.engine_cmd(h3mac.plan_job(job, "preview", base=self.dir), Path("/x/o"), Path("/x/p.json"))]
                cmd = command()
                self.assertIn(" ".join(h3mac.INT8_DECODE[-2:]), " ".join(cmd))
                self.assertTrue(set(h3mac.INT8_DECODE) <= set(cmd))
                self.assertEqual(tiles <= set(cmd), tight)
                self.assertEqual(bool(tiles & set(cmd)), tight)
                with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):
                    self.assertNotIn("--video-vae-w8a8", command())

    def test_an_extension_from_the_frames_takes_the_tone_of_the_source(self):
        """--context-match-tone: only next to --context-video, only with an engine that knows it, not with H3MAC_FAST_PATH=0."""
        flag, saved = h3mac.MATCH_TONE[0], h3mac.ENGINE

        def command(engine, **more):
            h3mac.ENGINE = FastPath.engine_with(self.dir, engine)
            plan = h3mac.plan_job({"id": "e", "type": "video", "mode": "ref", "aspect": "auto", "resolution": "480P", "seed": 1,
                                   "extend": "clip.mp4", "inputs": [], "prompt": "She walks on."}, "preview", base=self.dir)
            self.assertNotIn("skip", plan, plan.get("skip"))
            return [str(c) for c in h3mac.engine_cmd(dict(plan, **more), Path("/x/o"), Path("/x/p.json"))]
        try:
            tail = dict(tail="/x/tail.mp4")                            # run_job cuts it, then builds the command
            old, new = command("", **tail), command(flag, **tail)
            self.assertIn("--context-video", old)
            self.assertNotIn(flag, old)
            at = new.index(flag)
            self.assertEqual(new[:at] + new[at + 1:], old)             # nothing else changes
            self.assertNotIn(flag, command(flag, tail="/x/tail.mp4", hold_tail="/x/t.safetensors"))
            with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):
                self.assertNotIn(flag, command(flag, **tail))
            # and what it loses of the finest detail: the same rules
            sharp = command('"--sharpen"', **tail)
            at = sharp.index("--sharpen")
            self.assertEqual((sharp[:at] + sharp[at + 2:], sharp[at + 1]), (old, "0.3"))
            self.assertNotIn("--sharpen", command('"--sharpen"', tail="/x/tail.mp4", hold_tail="/x/t.safetensors"))
            with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):
                self.assertNotIn("--sharpen", command('"--sharpen"', **tail))
        finally:
            h3mac.ENGINE = saved

    def test_the_36_gb_warning_is_for_clips_that_keep_their_blocks(self):
        def warned(total, env=None, **kw):
            h3mac.total_memory_gb = lambda: total
            job = dict({"id": "r", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "720P", "seed": 1,
                        "seconds": 5, "inputs": ["face.png"], "prompt": "@圖片1 waves."}, **kw)
            with unittest.mock.patch.dict(os.environ, env or {}):
                plan = h3mac.plan_job(job, "preview", base=self.dir)
                self.assertNotIn("skip", plan, plan.get("skip"))
                cmd = h3mac.engine_cmd(plan, Path("/x/o"), Path("/x/p.json"))
            kept, cached = "--dit-resident-gb" in cmd, str(h3mac.BIG_CACHE_MB) in cmd
            text = " ".join(plan["warnings"])                                    # the warning and the command agree
            self.assertEqual([gb in text for gb in ("36 GB", "18 GB", "11 GB")], [kept, cached and not kept, not (kept or cached)])
            if plan["seconds"] == 5:                                             # twice the length: never timed on a small Mac
                long = h3mac.plan_job(dict(job, seconds=10, resolution="720P", mode="text", inputs=[], prompt="a fox"), "quality", base=self.dir)
                said = " ".join(long["warnings"])
                self.assertEqual(["30 GB" in said, "沒有在這種 Mac 上量過" in said], [total in (128, 256), total not in (128, 256)])
            return "36 GB" in text
        text, frames = dict(mode="text", inputs=[], prompt="a fox"), dict(mode="frames", inputs=[], first="face.png", prompt="a fox")
        self.assertTrue(warned(256))
        self.assertTrue(warned(128))
        self.assertTrue(warned(256, resolution="480P", seconds=10))
        video, walk = dict(inputs=["clip.mp4"], prompt="@影片1 again."), dict(aspect="auto", extend="clip.mp4", inputs=[],
                                                                            prompt="She walks on.")
        self.assertTrue(warned(256, resolution="480P", seconds=10, **video))
        self.assertTrue(warned(256, **walk))
        for total, env, kw in ((24, None, {}), (None, None, {}), (256, {"H3MAC_REF_W8A8": "0"}, {}),
                               (256, {"H3MAC_FAST_PATH": "0"}, {}), (256, None, text), (256, None, frames),
                               (24, None, dict(video, resolution="480P", seconds=10)), (24, None, walk)):
            with self.subTest(total=total, env=env, **kw):
                self.assertFalse(warned(total, env, **kw))

    def test_clips_take_the_v1_adapter_and_voice_lines_keep_v0_1(self):
        lora = lambda c: c[c.index("--turbo-lora") + 1]  # noqa: E731
        before = self.cmds(24)
        self.assertEqual([lora(c) for c in before], [str(h3mac.REF_TURBO)] * 3)      # v1.0 is not converted yet
        saved, h3mac.REF_TURBO_VIDEO = h3mac.REF_TURBO_VIDEO, self.models / "v1.0"
        try:
            write_adapter(h3mac.REF_TURBO_VIDEO)
            ref, drive, tts = self.cmds(24)
            self.assertEqual([lora(c) for c in (ref, drive, tts)], [str(h3mac.REF_TURBO_VIDEO)] * 2 + [str(h3mac.REF_TURBO)])
            for new, old in zip((ref, drive), before):                              # the adapter's path, nothing else
                self.assertEqual([a for a, b in zip(new, old) if a != b], [str(h3mac.REF_TURBO_VIDEO)])
            self.assertIn(h3mac.REF_TURBO_VIDEO_LABEL, h3mac.ref_weights(ref))
            self.assertIn(h3mac.REF_TURBO_LABEL, h3mac.ref_weights(tts))
            for value in ("v0.1", "0.1", "V0.1"):
                with unittest.mock.patch.dict(os.environ, H3MAC_REF_TURBO=value):
                    self.assertEqual(self.cmds(24), before)
            with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):         # speed only
                self.assertEqual(lora(self.cmds(24)[0]), str(h3mac.REF_TURBO_VIDEO))
            (h3mac.REF_TURBO_VIDEO / "shards" / "0").unlink()                       # an incomplete copy is not used
            self.assertEqual(self.cmds(24), before)
        finally:
            h3mac.REF_TURBO_VIDEO = saved

    def test_a_24_gb_mac_keeps_the_4bit_voice_dit(self):
        ref, drive, tts = self.cmds(24)                                    # default: W8A8 for Ref2VA video only
        self.assertIn("--w8a8-weights", ref)
        self.assertNotIn("--dit-resident-gb", drive)
        self.assertNotIn("--w8a8-weights", tts)
        self.assertEqual(tts[tts.index("--transformer") + 1], str(h3mac.TTS_Q4))

    def test_an_incomplete_store_is_not_used(self):
        os.environ["H3MAC_REF_W8A8"] = "1"
        (self.models / self.A.REF_W8A8_NAME / "block_007.safetensors").unlink()
        self.assertTrue(all("--w8a8-weights" not in c for c in self.cmds(256)))

    def test_results_name_the_weights_the_job_ran_with(self):
        ref, drive, tts = self.cmds(256)
        for c in (ref, drive, tts):
            self.assertIn("W8A8 projections", h3mac.ref_weights(["/usr/bin/time", "-l"] + c))
        ref, drive, tts = self.cmds(24)
        self.assertIn("W8A8 projections", h3mac.ref_weights(ref))
        self.assertEqual(h3mac.ref_weights(drive), h3mac.REF_WEIGHTS.replace("BF16 streamed",
                                                                             "BF16 with W8A8 projections built here"))
        self.assertIn("4-bit built here", h3mac.ref_weights(tts))
        os.environ["H3MAC_REF_W8A8"] = "0"
        ref, drive, tts = self.cmds(256)
        self.assertEqual([h3mac.ref_weights(c) for c in (ref, drive)], [h3mac.REF_WEIGHTS] * 2)
        self.assertIn("4-bit built here", h3mac.ref_weights(tts))


if __name__ == "__main__":
    unittest.main()
