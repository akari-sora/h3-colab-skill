# -*- coding: utf-8 -*-
"""h3mac.py without a GPU: manifest handling, skip reasons, engine command lines, results.json, media checks.

  python3 -m unittest discover -s tests          (or: uv run --no-project --python 3.12 python -m unittest ...)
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
        # without the Ref2VA weights a ref / tts / drive job says how to get them; text / frames are not affected
        for name in ("ref", "tts", "drive_audio"):
            self.assertIn("setup", h3mac.plan_job(cases[name], "preview")["skip"])
        self.assertIn("Colab", h3mac.plan_job(cases["image"], "preview")["skip"])  # every refusal names the way out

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
        self.assertNotIn("--drive-audio", plain)                   # a plain reference clip keeps its command
        for flag in ("--video-vae-decoder-only", "--video-vae-w8a8", "--dit-resident-gb"):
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

    def test_broken_manifest_is_refused_like_the_other_modes(self):
        path = self.manifest([text_job(id="bad id")])
        with self.assertRaises(SystemExit):
            h3mac.run(self.args(path))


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
            self.assertFalse(h3mac.plan_job(dict(job, aspect="9:16"), "preview", rng=random.Random(1)).get("fast_path"))
            r = h3mac.plan_job(job, "quality", rng=random.Random(1))
            self.assertFalse(r.get("fast_path"))
            h3mac.fast_path_ready = lambda: False
            self.assertFalse(h3mac.plan_job(job, "preview", rng=random.Random(1)).get("fast_path"))
        finally:
            h3mac.fast_path_ready = orig

if __name__ == "__main__":
    unittest.main()
