# -*- coding: utf-8 -*-
"""h3mac.py without a GPU: manifest handling, skip reasons, engine command lines, results.json, media checks.

  python3 -m unittest discover -s tests          (or: uv run --no-project --python 3.12 python -m unittest ...)
"""
import contextlib
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP_HOME = tempfile.mkdtemp(prefix="h3mac-home-")
os.environ["H3MAC_HOME"] = TMP_HOME  # before the import: run() takes its lock there, never in the real ~/h3
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import h3mac  # noqa: E402

PROMPT = "A lighthouse keeper climbs a spiral staircase at dusk, warm lamp light, slow push-in, waves outside."


def text_job(**kw):
    return dict({"id": "shot01", "type": "video", "mode": "text", "prompt": PROMPT, "seconds": 5,
                 "aspect": "16:9", "resolution": "480P", "seed": 7}, **kw)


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
    """mode ref (Ref2VA) and extend, with the weights check stubbed (no 68 GB on a test machine)."""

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

    def test_conform_and_join_make_one_longer_clip(self):
        tail, full = self.dir / "tail.mp4", self.dir / "full.mp4"
        h3mac.conform(self.dir / "prev.mp4", tail, 480, 864, True, tail=3.0)
        info, err = h3mac.media_check(tail)
        self.assertIsNone(err)
        self.assertAlmostEqual(info["duration"], 3.0, delta=0.15)
        h3mac.join_clips(self.dir / "prev.mp4", tail, full)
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
        for flag in ("--video-vae-w8a8", "--dit-resident-gb"):     # no W8A8 store here; blocks are kept for drive only
            self.assertNotIn(flag, plain)

    def test_text_mode_drive_has_only_the_recording_as_reference(self):
        p = h3mac.plan_job(self.job(mode="text", inputs=[], prompt="A singer on a stage sings <Audio 1>."), "preview",
                           base=self.dir)
        self.assertNotIn("skip", p)
        cmd = h3mac.engine_cmd(p, Path("/x/o.mp4"), Path("/x/p.json"))
        self.assertNotIn("--ref-image", cmd)
        self.assertIn("--drive-audio", cmd)
        self.assertEqual(len([c for c in cmd if c == "--ref-audio"]), 1)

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
                     "--stream-blocks", "--require-muxed-mp4", "--forward-profile-json", "--ffmpeg"):
            self.assertIn(flag, cmd)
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
        self.assertIn("types", json.loads(out.stdout))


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


class Interrupt(unittest.TestCase):
    def test_sigterm_stops_the_engine_and_records_the_job(self):
        """An agent's tool timeout or a closed terminal sends SIGTERM: the engine must not keep running orphaned."""
        d = Path(tempfile.mkdtemp(prefix="h3mac-int-"))
        (d / "manifest.json").write_text(json.dumps({"jobs": [text_job()]}), encoding="utf-8")
        marker = "301.7311"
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
        finally:
            h3mac.engine_cmd = orig
        self.assertLess(time.time() - t0, 3)
        self.assertEqual(res["status"], "error")  # no clip was written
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
        """Clips off the 2-NFE path: the bit-identical switches always, the int8 parts (W8A8 store of the FL2VA DiT, int8
        video VAE decode) up to the 480P area where the store is built. One gain to -16 LUFS, at most 20 dB, on every
        clip that makes its own sound; none on a locked recording, an extension or a voice line."""
        import h3mac_audio as A
        d = Path(tempfile.mkdtemp(prefix="h3mac-routes-"))
        saved = h3mac.int8_ready, h3mac.ref_ready, A.ref_w8a8_ready, h3mac.ENGINE
        store = str(h3mac.MODELS / h3mac.FAST_W8A8)
        same = [f for f in h3mac.DRIVE_SAME_OUTPUT if f.startswith("--") and f != "--dit-cache-mb"]
        frames = dict(mode="frames", first="pic.png")
        pics = dict(mode="ref", inputs=["pic.png", "voice.wav"], prompt="@圖片1 says hello in the voice of @音訊1.")
        routes = [  # (job, takes the switches, uses the FL2VA store, gets the gain)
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
                    for kw, switches, fl2va, gain in routes:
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
                            if switches and kw.get("type") != "tts" and not kw.get("drive_audio"):
                                # the 6 GB buffer cache only up to the clip size it was measured with
                                small = size == "480P" and kw.get("seconds", 5) == 5
                                self.assertEqual("--dit-cache-mb" in cmd, small)
                            if kw.get("type") == "tts" or kw.get("drive_audio"):
                                continue  # their switches have tests of their own
                            int8 = on and switches and size == "480P"
                            self.assertEqual(all(f in cmd for f in same), switches)
                            self.assertEqual("--video-vae-w8a8" in cmd, int8)
                            self.assertEqual(store in cmd, int8 and fl2va)
        finally:
            h3mac.int8_ready, h3mac.ref_ready, A.ref_w8a8_ready, h3mac.ENGINE = saved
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
                ((1280, 704, 5, 5), 1002.2)]
        try:
            h3mac.int8_ready, A.ref_w8a8_on = lambda: True, lambda h: True
            for args, measured in rows:
                self.assertAlmostEqual(h3mac.faster_estimate_s(*args), measured + h3mac.RUNNER_S, delta=0.02 * measured)
            quality = h3mac.plan_job(text_job(), "quality")
            self.assertEqual(quality["estimate_s"], h3mac.faster_estimate_s(864, 480, 5, 9))
            with unittest.mock.patch.dict(os.environ, H3MAC_FAST_PATH="0"):  # the numbers from before
                self.assertIsNone(h3mac.faster_estimate_s(864, 480, 5, 9))
                self.assertEqual(h3mac.plan_job(text_job(), "quality")["estimate_s"], 120.0 + 8 * 92.5)
            A.ref_w8a8_on = lambda h: False                              # the BF16 Ref2VA DiT: not measured with them
            self.assertIsNone(h3mac.faster_estimate_s(480, 864, 5, 5, 1, True))
        finally:
            h3mac.int8_ready, A.ref_w8a8_on = saved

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
        self.assertEqual(h3mac.RUN_STATE, {"pending": set(), "failed": set()})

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
        self.free, self.fail, self.damage = 100e9, set(), False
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
        self.assertEqual(ref[:ref.index("--w8a8-weights")], off[0])          # a plain ref job: only the store added
        self.assertEqual(drive[drive.index("--dit-resident-gb") + 1], "24")
        self.assertEqual(drive[drive.index("--memory-limit-gb") + 1], "32")
        self.assertEqual(tts[tts.index("--transformer") + 1], str(h3mac.REF_TRANSFORMER))   # not the 4-bit DiT
        self.assertEqual(tts[tts.index("--dit-resident-gb") + 1], "24")
        self.assertEqual(tts.count("--dit-resident-gb"), 1)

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
