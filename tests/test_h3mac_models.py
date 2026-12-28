# -*- coding: utf-8 -*-
"""Model sets ("model" in a job, H3MAC_MODEL): which weights every kind of job runs on, when a set may not be used, and where the
choice shows. The official model's own command lines are frozen in test_stock_argv.py.

  python3 -m unittest tests/test_h3mac_models.py
"""
import argparse
import contextlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_stock_argv as stock  # noqa: E402  the same jobs, Macs and "everything is installed"
from model_set import TITLES, make_set  # noqa: E402

h3mac, A, M = stock.h3mac, stock.h3mac_audio, stock.h3mac.M
import h3jobs  # noqa: E402
import h3mcp  # noqa: E402
import h3run  # noqa: E402
import h3ui  # noqa: E402

IMAGE_READY = h3mac.image_ready
PICTURE = {"id": "p", "type": "image", "prompt": "A red fox in the snow.", "size": "1K", "aspect": "16:9", "seed": 7}


def after(cmd, flag):
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


@unittest.skipUnless(h3mac.ffmpeg_exe(), "no ffmpeg on this machine")
class Sets(stock.StockArgv):
    """Everything is installed and models/community/v3 is whole."""
    test_stock_command_lines_are_unchanged = test_what_a_user_gets_is_unchanged = None
    test_the_pinned_engine_has_every_switch = test_the_switch_off_gives_the_command_lines_from_before = None

    def setUp(self):
        self.models = Path(tempfile.mkdtemp(prefix="h3mac-models-")).resolve()
        self.root = make_set(self.models)
        real = h3mac.ref_ready
        self.patches = [mock.patch.object(h3mac, "MODELS", self.models), mock.patch.object(h3mac, "ref_ready", real),
                        mock.patch.dict(os.environ)]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("H3MAC_MODEL", None)
        self.addCleanup(shutil.rmtree, self.models, True)

    def cmd(self, job, profile="preview"):
        """The engine's command for a job, or its skip reason."""
        plan = h3mac.plan_job(job, profile, rng=random.Random(1), base=self.dir, batch_ids=[job["id"]])
        if "skip" in plan:
            return plan["skip"]
        if job["type"] == "image":
            return h3mac.image_engine_cmd(plan, self.dir / "p.png", self.dir / "p.json", self.dir / "p.txt")
        return h3mac.engine_cmd(plan, self.dir / "t.mp4", self.dir / "t.json")

    @contextlib.contextmanager
    def pictures(self):
        with mock.patch.multiple(h3mac, image_ready=lambda: True, image_merged_ready=lambda: True):
            yield

    def every(self):
        return [(name, job, profile) for name, job, profile, _ in stock.CASES + stock.MORE]

    def test_every_kind_of_job_runs_on_the_set(self):
        for mac, (chip, memory) in stock.MACS.items():
            with self.everything_installed(chip, memory):
                for name, job, profile in self.every():
                    for env in ({}, {"H3MAC_FAST_PATH": "0"}, {"H3MAC_REF_W8A8": "0"}):
                        with self.subTest(mac=mac, name=name, env=env), mock.patch.dict(os.environ, env):
                            cmd = self.cmd(dict(job, model="v3"), profile)
                            self.assertEqual([after(cmd, f) for f in ("--transformer", "--w8a8-weights", "--text-encoder")],
                                             [str(self.root / d) for d in ("transformer", "w8a8", "text_encoder")])
                            self.assertEqual([cmd.count(f) for f in ("--w8a8-weights", "--w8a8-prefetch")], [1, 1])
                            self.assertLessEqual(cmd.count("--dit-resident-gb"), 1)
                            # the vision tower is not in the converted encoder: it stays the official one
                            self.assertIn(after(cmd, "--vision-encoder"), (None, str(self.models / "MiniMax-H3/FL2VA/text_encoder")))

    def test_a_part_the_set_does_not_have_is_the_official_one(self):
        make_set(self.models, "words", parts=["text_encoder"])
        make_set(self.models, "film", parts=["transformer"])
        with self.everything_installed(*stock.MACS["M6, 24 GB"]), self.pictures():
            for name, job, profile in self.every():
                with self.subTest(name):
                    plain, words, film = (self.cmd(dict(job, model=m), profile) for m in ("official", "words", "film"))
                    self.assertEqual(plain, self.cmd(job, profile))
                    at = plain.index("--text-encoder") + 1
                    self.assertEqual(words[at], str(self.models / "community" / "words" / "text_encoder"))
                    self.assertEqual(words[:at] + words[at + 1:], plain[:at] + plain[at + 1:])
                    self.assertEqual(after(film, "--text-encoder"), str(self.models / h3mac.TE4))
            self.assertEqual(self.cmd(dict(PICTURE, model="words")), self.cmd(PICTURE))

    def test_a_set_draws_its_pictures_on_its_own_dit(self):
        """Its DiT, its store and the LoRA that makes a picture model of H3; never the merged store, which is the official DiT."""
        film = make_set(self.models, "film", parts=["transformer"])
        make_set(self.models, "eyes", parts=["p-image"])
        with self.everything_installed(*stock.MACS["M5 Ultra, 256 GB"]):
            for merged in (True, False):
                with self.subTest(merged=merged), self.pictures(), mock.patch.object(h3mac, "image_merged_ready", lambda: merged):
                    plain = self.cmd(PICTURE)
                    self.assertEqual("--lora" in plain, not merged)
                    for name, root, reader in (("v3", self.root, self.root / "p-image"), ("film", film, h3mac.IMAGE_DIR)):
                        plan = h3mac.plan_job(dict(PICTURE, model=name), "preview", base=self.dir)
                        one = h3mac.image_engine_cmd(plan, self.dir / "p.png", self.dir / "p.json", self.dir / "p.txt")
                        for cmd in (one, h3mac.image_batch_engine_cmd([plan, plan], self.dir / "b.json")):
                            self.assertEqual([after(cmd, f) for f in ("--transformer", "--w8a8-weights", "--lora", "--p-image")],
                                             [str(p) for p in (root / "transformer", root / "w8a8", h3mac.IMAGE_LORA, reader)])
                            self.assertEqual([cmd.count(f) for f in ("--transformer", "--w8a8-weights", "--lora")], [1, 1, 1])
                    eyes = self.cmd(dict(PICTURE, model="eyes"))             # no DiT of its own: only the text encoder changes
                    at = plain.index("--p-image") + 1
                    self.assertEqual(eyes[at], str(self.models / "community" / "eyes" / "p-image"))
                    self.assertEqual(eyes[:at] + eyes[at + 1:], plain[:at] + plain[at + 1:])

    @contextlib.contextmanager
    def picture_files(self):
        """Every file of the pictures and the merged store, but not the LoRA: gives its path."""
        lora = self.models / "lora.safetensors"
        for f in (f for asset in h3mac.IMAGE_ASSETS for f in asset[4]):
            for root in (h3mac.MODELS / "P-Image-OSS", self.root / "p-image"):
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                if not (root / f).exists():
                    (root / f).write_text("{}", encoding="utf-8")
        index = h3mac.MODELS / "P-Image-OSS" / "text_encoder" / "model.safetensors.index.json"
        index.write_text(json.dumps({"weight_map": {"a": "one.safetensors"}}), encoding="utf-8")
        (index.parent / "one.safetensors").write_text("x", encoding="utf-8")
        with mock.patch.multiple(h3mac, IMAGE_LORA=lora, IMAGE_DIR=h3mac.MODELS / "P-Image-OSS", image_ready=IMAGE_READY,
                                 image_engine_ready=lambda: True, image_merged_ready=lambda: True):
            yield lora

    def test_a_set_without_the_picture_lora_draws_nothing(self):
        """The merged store has the LoRA inside, a set's own DiT has not: said, not drawn on the official model."""
        with self.everything_installed(*stock.MACS["M5 Ultra, 256 GB"]), self.picture_files() as lora:
            self.assertIn("--prompt-file", self.cmd(PICTURE))
            self.assertEqual(self.cmd(dict(PICTURE, model="v3")), h3mac.SKIP["image"])
            lora.write_text("x", encoding="utf-8")
            self.assertIn("--lora", self.cmd(dict(PICTURE, model="v3")))

    def test_check_looks_at_the_pictures_of_the_installs_own_set(self):
        """check speaks of the job that names no model: a set's own DiT needs the LoRA, also where the merged store is there."""
        make_set(self.models, "words", parts=["text_encoder"])
        (make_set(self.models, "broken") / "p-image" / "text_encoder" / "model.safetensors.index.json").unlink()

        def says(name):
            with mock.patch.dict(os.environ, H3MAC_MODEL=name), contextlib.redirect_stdout(io.StringIO()) as out:
                h3mac.check()
            return "\n".join(line for line in out.getvalue().splitlines() if "模型組" not in line and "生圖" in line)

        merged = "✅ 生圖（P-Image-OSS：合併好的 W8A8 store＋文字編碼器＋圖片 VAE）也裝好了"
        with self.picture_files() as lora:
            self.assertEqual([says(name) for name in ("official", "words", "broken")], [merged] * 3)   # broken: said in a line of its own
            missing = says("v3")
            for part in ("⚠️", TITLES["transformer"], "LoRA", "image 工作會跳過", "setup"):
                self.assertIn(part, missing)
            self.assertNotIn("也裝好了", missing)
            lora.write_text("x", encoding="utf-8")
            there = says("v3")
            self.assertTrue(there.startswith("✅ 生圖") and there.endswith("也裝好了"), there)
            self.assertIn(TITLES["transformer"], there)
            self.assertNotIn("合併", there)
            self.assertEqual(says("official"), merged)

    def test_the_job_decides_then_the_manifest_then_the_install(self):
        def of(manifest):
            path = self.dir / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            return [h3mac.job_model(j) for j in h3run.load_manifest(path)[0]["jobs"]]
        jobs = [stock.text(id="a"), stock.text(id="b", model="mine"), stock.text(id="c", model="official"), dict(PICTURE, id="d")]
        self.assertEqual(of({"jobs": jobs}), ["official", "mine", "official", "official"])
        self.assertEqual(of({"jobs": jobs, "model": "v3"}), ["v3", "mine", "official", "v3"])
        with mock.patch.dict(os.environ, H3MAC_MODEL="env"):
            self.assertEqual(of({"jobs": jobs}), ["env", "mine", "official", "env"])
            self.assertEqual(of({"jobs": jobs, "model": "official"}), ["official", "mine", "official", "official"])
        for bad in ("../v3", "V3", "", 3, None, ["v3"], "v3/x"):
            with self.subTest(bad), self.assertRaises(SystemExit) as e:
                of({"jobs": [stock.text(id="a", model=bad)]})
            self.assertIn("a：model 要是 official，或模型組的名稱", str(e.exception))

    def test_a_set_that_is_not_whole_is_refused_and_never_swapped(self):
        """One fault at a time: the reason names it, and the job does not run on the official model instead."""
        def gone(name):
            return lambda root: (root / name).unlink()

        def edit(name, change):
            def do(root):
                data = json.loads((root / name).read_text(encoding="utf-8"))
                change(data)
                (root / name).write_text(json.dumps(data), encoding="utf-8")
            return do
        faults = {
            "沒有這一組": gone("set.json"),
            "沒有這一組（沒有讀得懂的 set.json）": edit("set.json", lambda d: d.update(format="another")),
            "影片模型（transformer）還沒有做完": gone("transformer/SOURCE.json"),
            "影片模型（transformer）少 1 個檔案（two.safetensors）": gone("transformer/two.safetensors"),
            "影片模型（transformer）沒有 model.safetensors.index.json": gone("transformer/model.safetensors.index.json"),
            "（w8a8）是用另一個模型做的": edit("w8a8/w8a8_manifest.json", lambda d: d["source"].update(sha256="other")),
            "（w8a8）還沒有做完": edit("w8a8/w8a8_manifest.json", lambda d: d["blocks"].pop("49")),
            "（w8a8）少 1 個檔案或大小不對（block_07": lambda root: (root / "w8a8/block_07.safetensors").write_text("ab"),
            "文字編碼器（text_encoder）沒有 quant_config.json": gone("text_encoder/quant_config.json"),
            "生圖的文字編碼器（p-image）少 1 個檔案": gone("p-image/text_encoder/one.safetensors"),
        }
        with self.everything_installed(*stock.MACS["M6, 24 GB"]), self.pictures():
            for n, (why, fault) in enumerate(faults.items()):
                name = f"broken{n}"
                fault(make_set(self.models, name))
                for job in (stock.text(), {"id": "t", "type": "tts", "prompt": stock.LINE}, PICTURE):
                    with self.subTest(why, job=job["type"]):
                        said = self.cmd(dict(job, model=name))
                        self.assertIsInstance(said, str)
                        for part in (why, f"模型組 {name} 不能用", h3mac.ONLY_KNOWN, "沒有換成官方模型"):
                            self.assertIn(part, said)
                        self.assertNotIn(f"setup --model {name}", said)  # setup cannot make this one
            self.assertIn("沒有這一組", self.cmd(stock.text(model="nobody")))
            self.assertIn("跑 `sh h3mac.sh setup --model v3`", h3mac.not_whole({"name": "v3", "problems": ["x"]}))

    def test_a_clip_from_a_picture_takes_the_official_steps(self):
        """Three forwards up to 5.5 s, four above, with a last picture and with H3MAC_PICTURE_TURBO=0; four without the LoRA, and the plan
        says so where three were possible."""
        job = stock.text(mode="frames", first="a.png", aspect="auto")
        make_set(self.models, "words", parts=["text_encoder"])
        three, four = (h3mac.PICTURE_TURBO, "4"), (h3mac.TURBO_LORA, "5")
        ready = h3mac.adapter_ready

        def made(name, **kw):
            plan = h3mac.plan_job(dict(job, model=name, **kw), "preview", rng=random.Random(1), base=self.dir)
            with h3mac.using_model(name):
                cmd = [str(x) for x in h3mac.engine_cmd(plan, self.dir / "o.mp4", self.dir / "p.json")]
            return (Path(after(cmd, "--turbo-lora")).name, after(cmd, "--steps")), [w for w in plan["warnings"] if "三步 LoRA" in w]

        with self.everything_installed(*stock.MACS["M5 Ultra, 256 GB"]):
            for name in ("official", "words", "v3"):
                with self.subTest(name):
                    self.assertEqual(made(name), (three, []))
                    self.assertEqual(made(name, seconds=5.5), (three, []))
                    self.assertEqual(made(name, seconds=6), (four, []))
                    self.assertEqual(made(name, last="b.png"), (four, []))
                    self.assertEqual(made(name, first=None, last="b.png"), (four, []))
                    with mock.patch.dict(os.environ, H3MAC_PICTURE_TURBO="0"):
                        self.assertEqual(made(name), (four, []))
                    with mock.patch.object(h3mac, "adapter_ready", lambda folder, hashes=False: Path(folder).name != h3mac.PICTURE_TURBO and ready(folder, hashes)):
                        steps, said = made(name)
                        self.assertEqual((steps, len(said)), (four, 1))
                        self.assertIn("改走四步", said[0])
                        self.assertIn("跑 setup", said[0])
                        self.assertEqual(made(name, seconds=6), (four, []))    # four anyway: nothing to say
                        self.assertEqual(made(name, last="b.png"), (four, []))

    def test_a_text_clip_takes_the_steps_its_job_asks_for(self):
        """2: the default's fast path. 4: the standard way, as where the two-step LoRA is missing. 8: as with "fast": false. The same
        for MiniMax's video model and another one."""

        def made(profile="preview", **job):
            """The command, the plan without the warnings, and the warnings."""
            plan = h3mac.plan_job(stock.text(**job), profile, rng=random.Random(1), base=self.dir)
            self.assertNotIn("skip", plan, plan.get("skip"))
            with h3mac.using_model(job.get("model")):
                cmd = [str(x) for x in h3mac.engine_cmd(plan, self.dir / "o.mp4", self.dir / "p.json")]
                plan["says"] = h3mac.forwards(plan)
            return cmd, dict(plan, warnings=None), plan["warnings"]

        for mac in stock.MACS.values():
            for model in ({}, {"model": "v3"}):
                with self.everything_installed(*mac), mock.patch.object(h3mac, "fast_path_ready", lambda: True):
                    for kw in ({}, {"aspect": "9:16"}, {"seconds": 10}, {"resolution": "720P"}, {"prompt": stock.SPOKEN}):
                        with self.subTest(mac=mac, **model, **kw):
                            kw = dict(model, **kw)
                            default, two, four, eight = made(**kw), made(steps=2, **kw), made(steps=4, **kw), made(steps=8, **kw)
                            self.assertEqual([x[1]["steps"] - 1 for x in (default, two, four, eight)], [2, 2, 4, 8])
                            self.assertEqual(two, default)
                            with mock.patch.object(h3mac, "fast_path_ready", lambda: False):
                                self.assertEqual(four, made(**kw))
                            self.assertIn("4 次 DiT", four[1]["says"])
                            self.assertNotIn("fast_path", four[1])
                            self.assertEqual(eight[:2], made(fast=False, **kw)[:2])
                            self.assertFalse([w for w in eight[2] if "fast" in w])
                            self.assertLess(default[1]["estimate_s"], four[1]["estimate_s"])
                            self.assertLess(four[1]["estimate_s"], eight[1]["estimate_s"])
                    self.assertEqual(made(steps=8, profile="quality", **model), made(profile="quality", **model))
                    self.assertEqual(made(steps=4, seconds=15, **model), made(seconds=15, **model))   # what such a clip takes anyway
                    for kw, blocks_stay in (({"steps": 4}, True), ({"mode": "frames", "first": "a.png"}, False)):     # the official model's peak is not a set's
                        cmd, _, warned = made(seconds=10, **kw, **model)
                        self.assertEqual("--dit-resident-gb" in cmd, bool(model) and blocks_stay and mac[1] >= 128)
                        self.assertEqual(any("18 GB" in w for w in warned), mac[1] >= 128 and "--dit-resident-gb" not in cmd)
                    self.assertEqual(made(steps=2, quick=True, **model), made(quick=True, **model))
                    self.assertEqual(made(steps=2, fast=True, **model), made(**model))
                    self.assertEqual(made(steps=4, fast=True, **model), made(steps=4, **model))       # true: only not the 8 steps
                    self.assertEqual(made(steps=8, fast=False, **model), made(fast=False, **model))

    def test_steps_that_cannot_be_are_refused_with_the_reason(self):
        picture = {"id": "p", "type": "image", "prompt": "a cat", "steps": 4}
        voice = {"id": "v", "type": "tts", "prompt": stock.SPOKEN, "steps": 4}
        with self.everything_installed(*list(stock.MACS.values())[-1]), self.pictures(), mock.patch.object(h3mac, "fast_path_ready", lambda: True):
            for model in ({}, {"model": "v3"}):
                for profile, says, jobs in (
                        ("preview", "只能寫 2、4 或 8", [stock.text(steps=x) for x in (0, 1, 3, 5, 9, -4, True, 4.0, "4", None, [4])]),
                        ("preview", "只能用在純文字", [stock.text(steps=4, mode="frames", first="pic.png"), stock.text(steps=4, mode="ref"),
                                                 {k: v for k, v in stock.text(steps=4).items() if k != "mode"},
                                                 stock.text(steps=4, drive_audio="voice.wav"), stock.text(steps=4, extend="clip.mp4"), picture, voice]),
                        ("preview", '"fast": false', [stock.text(steps=n, fast=False) for n in (2, 4)]),
                        ("preview", '"fast": true', [stock.text(steps=8, fast=True)]),
                        ("preview", '"quick": true', [stock.text(steps=n, quick=True) for n in (4, 8)]),
                        ("quality", "quality", [stock.text(steps=n) for n in (2, 4)]),
                        ("preview", "480P 或 720P、5～10 秒", [stock.text(steps=2, seconds=s) for s in (3, 12, 15)])):
                    for job in jobs:
                        with self.subTest(says, **job):
                            self.assertIn(says, h3mac.plan_job(dict(job, **model), profile, base=self.dir)["skip"])
            with mock.patch.object(h3mac, "fast_path_ready", lambda: False):
                self.assertIn("setup", h3mac.plan_job(stock.text(steps=2), "preview", base=self.dir)["skip"])

    def test_the_4bit_voice_model_is_the_official_ones(self):
        """tts_q4_ready itself, with every file of the 4-bit DiT there: only the official video model speaks with it."""
        make_set(self.models, "words", parts=["text_encoder"])
        for rel in h3mac.read_manifest(h3mac.TTS_Q4_MANIFEST):
            (self.models / "q4" / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.models / "q4" / rel).touch()
        with mock.patch.object(h3mac, "TTS_Q4", self.models / "q4"):
            got = {}
            for name in ("official", "words", "v3"):
                with h3mac.using_model(name):
                    got[name] = h3mac.tts_q4_ready()
        self.assertEqual(got, {"official": True, "words": True, "v3": False})

    def test_what_the_results_say_ran(self):
        words = {"text": ("Singularity V3 DiT", "Ultra Heretic for H3 text encoder (4-bit)"),
                 "ref": ("MiniMax-H3 Singularity V3 (BF16 with W8A8", "Ultra Heretic for H3 text encoder (4-bit)")}
        with self.everything_installed(*stock.MACS["M5 Ultra, 256 GB"]), self.pictures():
            for job, want in ((stock.text(), words["text"]), (stock.text(mode="frames", first="a.png", aspect="auto"), words["text"]),
                              (stock.text(mode="ref", inputs=["lin.png"], prompt="@圖片1 waves."), words["ref"])):
                for model in ("v3", "official"):
                    plan = h3mac.plan_job(dict(job, model=model), "preview", base=self.dir)
                    label = h3mac.clip_weights(plan, h3mac.engine_cmd(plan, "o.mp4", "p.json"))
                    for w in want:
                        self.assertEqual(w in label, model == "v3", label)
                    self.assertEqual("Argus" in label, model == "official" and want is words["text"], label)
            ours = h3mac.image_weights(h3mac.plan_job(dict(PICTURE, model="v3"), "preview", base=self.dir))
            for part in ("MiniMax-H3 Singularity V3 (W8A8 store) + P-Image-OSS LoRA", "with the changes of Qwen3-VL-4B Heretic"):
                self.assertIn(part, ours)
            for part in ("FL2VA", "Argus", "merged"):
                self.assertNotIn(part, ours)
            self.assertEqual(h3mac.image_weights(h3mac.plan_job(PICTURE, "preview", base=self.dir)), h3mac.IMAGE_MERGED_WEIGHTS)

    def test_a_batch_never_mixes_sets(self):
        """run(): pictures of different sets in different engine processes, and each job's results name its set."""
        jobs = [dict(PICTURE, id="a", model="v3"), dict(PICTURE, id="b", model="v3"), dict(PICTURE, id="c"), dict(PICTURE, id="d"),
                dict(PICTURE, id="e", model="gone"), stock.text(id="f", model="v3")]
        (self.dir / "manifest.json").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        ran = []

        def together(group, plans, *a, on_done=None, **k):
            cmd = h3mac.image_batch_engine_cmd([plans[j["id"]] for j in group], "b.json")
            ran.append(("".join(j["id"] for j in group), Path(after(cmd, "--p-image")).parent.name))
            for j in group:
                on_done(j["id"], dict(h3mac.image_result(plans[j["id"]], 0, 1, "none"), status="done", file="x"))
        one = lambda j, plan, *a: ran.append((j["id"], plan.get("model"))) or {"status": "done", "file": "x", "seconds_used": 1}  # noqa: E731
        said = io.StringIO()
        with self.everything_installed(*stock.MACS["M6, 24 GB"]), self.pictures(), contextlib.redirect_stdout(said), \
                mock.patch.multiple(h3mac, run_image_batch=together, run_job=one, check=lambda **k: True, peak_memory_gb=lambda log: None):
            h3mac.run(argparse.Namespace(manifest=str(self.dir / "manifest.json"), confirmed=True, force=True, profile="preview"))
        self.assertEqual(ran, [("ab", "v3"), ("cd", h3mac.IMAGE_DIR.parent.name), ("f", "v3")])
        res = json.loads((self.dir / "out" / "results.json").read_text(encoding="utf-8"))
        self.assertEqual([res[k].get("model") for k in "abcd"], ["v3", "v3", "official", "official"])
        self.assertEqual(res["e"]["status"], "skipped")
        self.assertNotIn("unsupported", res["e"])
        self.assertIn("模型組 v3", said.getvalue())

    def test_voice_lines_of_another_set_get_another_worker(self):
        worker, started = A.TTSWorker(h3mac), []
        fake = mock.Mock(poll=lambda: None)
        fake.stdout.readline = lambda: json.dumps({"rc": 0}) + "\n"
        with mock.patch.object(A.TTSWorker, "start", lambda w, *a: (started.append(1), setattr(w, "proc", fake), setattr(w, "log", mock.Mock()))), \
                mock.patch.object(A.select, "select", lambda *a: ([1], [], [])), \
                mock.patch.object(h3mac, "tts_result", lambda *a: {"status": "done"}), \
                self.everything_installed(*stock.MACS["M6, 24 GB"]):
            (self.dir / ".h3mac").mkdir(exist_ok=True)
            count = []
            for model in ("official", "official", "v3", "v3", "official"):
                job = {"id": "l", "type": "tts", "prompt": stock.LINE, "seed": 1, "model": model}
                worker.run(job, h3mac.plan_job(job, "preview", base=self.dir), self.dir / ".h3mac", self.dir, 0)
                count.append(len(started))
        self.assertEqual(count, [1, 1, 2, 2, 3])

    def test_caps_plan_and_check_show_the_choice(self):
        (make_set(self.models, "half") / "text_encoder" / "SOURCE.json").unlink()
        manifest = self.dir / "manifest.json"
        manifest.write_text(json.dumps({"model": "v3", "jobs": [stock.text(id="a"), stock.text(id="b", model="official")]}), encoding="utf-8")
        with self.everything_installed(*stock.MACS["M6, 24 GB"]), self.pictures(), mock.patch.object(h3mac, "engine_ready", lambda: (True, None)):
            caps = h3mac.capabilities()
            rows = {m["name"]: m for m in caps["models"]}
            self.assertEqual({k: (m["ok"], m["default"], m["types"]["video"]["ok"]) for k, m in rows.items()},
                             {"official": (True, True, True), "half": (False, False, False), "v3": (True, False, True)})
            self.assertEqual(caps["types"], rows["official"]["types"])
            self.assertEqual(rows["v3"]["parts"], TITLES)
            self.assertIn("還沒有做完", rows["half"]["types"]["tts"]["reason"])
            with mock.patch.dict(os.environ, H3MAC_MODEL="half"):
                caps = h3mac.capabilities()
                self.assertEqual((caps["fast_path"], caps["types"]["video"]["ok"], caps["types"]["image"]["ok"]), (False, False, False))
            with mock.patch.dict(os.environ, H3MAC_MODEL="nobody"):
                self.assertIn("nobody", [m["name"] for m in h3mac.capabilities()["models"] if m["default"] and not m["ok"]])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                h3mac.plan_report(argparse.Namespace(manifest=str(manifest), profile="preview"))
            told = json.loads(out.getvalue())
            self.assertEqual([j["model"] for j in told["jobs"]], ["v3", "official"])
            self.assertIn("模型組 v3", told["summary"])
        for env, mark in (("official", "⚠️ 模型組 half 不能用"), ("half", "❌ 模型組 half 不能用")):
            out = io.StringIO()
            with mock.patch.dict(os.environ, H3MAC_MODEL=env), contextlib.redirect_stdout(out):
                h3mac.check()
            self.assertIn("✅ 模型組 v3（Singularity V3 with the Heretic text encoders）：影片模型、文字編碼器、生圖的文字編碼器", out.getvalue())
            self.assertIn(mark, out.getvalue())

    def test_setup_makes_the_set_with_the_engines_script(self):
        script = h3mac.ENGINE / "scripts" / "convert_community_model.py"
        with mock.patch.object(h3mac, "sh") as sh, contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertFalse(h3mac.add_model_set("v3"))                  # an engine from before the script
            sh.assert_not_called()
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text("", encoding="utf-8")
            self.addCleanup(script.unlink)
            self.assertTrue(h3mac.add_model_set("v3"))
            sh.assert_called_once_with([h3mac.PY, script, "v3", "--models", self.models])
            self.assertFalse(h3mac.add_model_set("other"))               # the script ended well and left no set
            sh.side_effect = subprocess.CalledProcessError(1, "x")
            self.assertFalse(h3mac.add_model_set("v3"))
        self.assertIn("H3MAC_MODEL=v3", said.getvalue())

    def test_setup_refuses_a_set_it_cannot_make_before_it_starts(self):
        for name, says in (("other", h3mac.ONLY_KNOWN), ("v3.1", h3mac.ONLY_KNOWN), ("../v3", h3mac.M.NAME_RULE)):
            with self.subTest(name), mock.patch.object(sys, "argv", ["h3mac.py", "setup", "--model", name]), \
                    mock.patch.object(h3mac, "setup") as setup, self.assertRaises(SystemExit) as e:
                h3mac.main()
            setup.assert_not_called()
            self.assertIn(says, str(e.exception))
        for name in (None, "official", "v3"):
            argv = ["h3mac.py", "setup"] + (["--model", name] if name else [])
            with self.subTest(name), mock.patch.object(sys, "argv", argv), mock.patch.object(h3mac, "setup") as setup, \
                    mock.patch.object(h3mac, "add_model_set", return_value=True) as add:
                h3mac.main()
            setup.assert_called_once()
            self.assertEqual([c.args for c in add.call_args_list], [("v3",)] if name == "v3" else [])

    def test_the_command_lines_of_a_set_are_frozen(self):
        """stock_argv_model.json: what "model": "v3" gives, per Mac and job, as stock_argv_full.json does for the official model."""
        got = {}
        for mac, (chip, memory) in stock.MACS.items():
            with self.everything_installed(chip, memory), self.pictures():
                for name, job, profile in self.every():
                    line = stock.shlex.join(self.argv(dict(job, model="v3"), profile, True))
                    got[f"{mac}: {name}"] = line.replace(str(self.models), "<HOME>/models")
        self.compare(HERE / "stock_argv_model.json", got)


class Around(unittest.TestCase):
    """The other routes, the queue, the page and MCP."""

    def test_the_other_routes_say_that_they_have_no_sets(self):
        for jobs, says in (([stock.text(id="a", model="v3")], "a 寫了 model"), ([stock.text(id="a", model="official")], ""), ([stock.text(id="a")], "")):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                h3run.mac_models_only({"jobs": jobs})
            self.assertEqual(bool(out.getvalue()), bool(says))
            self.assertIn(says, out.getvalue())

    def test_the_other_routes_name_the_fields_that_only_the_mac_reads(self):
        jobs = [stock.text(id="a", quick=True, from_clip=False), stock.text(id="b", quick=True, steps=2, extend_from="latent"),
                {"id": "c", "type": "tts", "pronounce": {"x": "y"}}]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            h3run.mac_models_only({"jobs": jobs})
        self.assertEqual([line.split("：")[0] for line in out.getvalue().splitlines()], ["⚠️ a、b 寫了 quick", "⚠️ b 寫了 steps", "⚠️ b 寫了 extend_from", "⚠️ c 寫了 pronounce"])

    def test_the_page_and_mcp_pass_the_choice_on(self):
        job = h3ui.build_job("text", {"prompt": "x", "model": "v3"}, lambda field: [])[0]
        self.assertEqual(job["model"], "v3")
        self.assertNotIn("model", h3ui.build_job("text", {"prompt": "x"}, lambda field: [])[0])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "manifest.json"
            path.write_text(json.dumps({"model": "v3", "jobs": [stock.text(id="a"), stock.text(id="b", model="official")]}), encoding="utf-8")
            jobs, _ = h3mcp.Server.manifest_jobs(None, {"manifest": str(path)})
        self.assertEqual([j["model"] for j in jobs], ["v3", "official"])

    def test_a_job_made_again_keeps_the_set_it_ran_on(self):
        with tempfile.TemporaryDirectory() as d:
            store = h3jobs.Store(home=d, runner=["true"])
            rec = store.submit([stock.text(id="a"), stock.text(id="b", model="v3"), stock.text(id="c")], "batch")
            out = store.job_dir(rec["id"]) / "out"
            out.mkdir()
            (out / "results.json").write_text(json.dumps({"a": {"seed": 1, "model": "v3"}, "b": {"seed": 2}}), encoding="utf-8")
            again = store.rerun(rec["id"])
            jobs = json.loads((store.job_dir(again["id"]) / "manifest.json").read_text(encoding="utf-8"))["jobs"]
        self.assertEqual([j.get("model") for j in jobs], ["v3", "v3", None])


if __name__ == "__main__":
    unittest.main()
