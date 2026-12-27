"""Voice lines in one engine process, and the AdaLN cache warmed for every job shape (h3mac.py's audio helpers).

Two or more `tts` jobs in a row run in one engine worker (engine scripts/generate_worker.py): the pipeline is loaded
once, the 4-bit DiT's resident blocks and the audio VAE stay loaded between lines (the text encoder streams per
line, from the page cache after the first). Each line is sent only when the one before it is finished and cut, so `voices: ["@line01"]`
works as it does today. Each request is the argument list a single run of that line gets (h3mac.engine_cmd), so the
line's WAV is the file a single run writes (md5); a one-line job keeps the single-run path.

`h3mac.py warm-cache` runs four tiny clips so the AdaLN cache under CACHE holds every timestep table these jobs use
(voice line with and without a voice, recording-driven clip with and without a picture), for a service that hands
jobs a copy of the cache.
"""

from __future__ import annotations

import json
import os
import select
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

# Keeping the text encoder's layers loaded (engine --keep-text-encoder, ~13 GB beside the 10.8 GB DiT) is not used:
# M5 Ultra, batch of 5 lines, n=3: 40.0 s kept against 39.4 s streamed (the fast stream reads from the page cache
# once the first line has warmed it), at 28.5 GB peak against 14.8 GB. None = never.
KEEP_TEXT_ENCODER_MIN_GB = None
WORKER_MEMORY_LIMIT_GB = 48


def wants_worker(h, jobs, j, plans, worker) -> bool:
    """A tts job runs in the worker when one is already open, or when the next job is a tts job too."""
    if j["type"] != "tts" or "skip" in plans[j["id"]]:
        return False
    if worker.alive():
        return True
    later = jobs[[x["id"] for x in jobs].index(j["id"]) + 1:]
    return bool(later) and later[0]["type"] == "tts" and "skip" not in plans[later[0]["id"]]


class TTSWorker:
    """One engine worker for a run of tts jobs; closed when a job of another kind comes, and at the end."""

    def __init__(self, h):
        self.h = h            # the h3mac module (it may be __main__)
        self.proc = None
        self.model = None     # the model set it was started for (plan["model"])
        self.n = 0

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def keep_text_encoder(self) -> bool:
        return KEEP_TEXT_ENCODER_MIN_GB is not None and (self.h.total_memory_gb() or 0) >= KEEP_TEXT_ENCODER_MIN_GB

    def argv(self, plan, wav) -> list[str]:
        """The single-run argument list of this line (h3mac.engine_cmd), with the worker's memory limit."""
        cmd = self.h.engine_cmd(plan, wav, None)[2:]          # drop the engine python and scripts/generate.py
        if self.keep_text_encoder():
            cmd[cmd.index("--memory-limit-gb") + 1] = f"{WORKER_MEMORY_LIMIT_GB:g}"
        return cmd

    def start(self, work: Path, lock_fd):
        h = self.h
        cmd = ["/usr/bin/time", "-l", str(h.PY), "-I", str(h.ENGINE / "scripts" / "generate_worker.py")]
        if self.keep_text_encoder():
            cmd.append("--keep-text-encoder")
        self.log = open(work / "_tts_worker.log", "a", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                     bufsize=1, pass_fds=(lock_fd,) if lock_fd is not None else (),
                                     start_new_session=True,
                                     env=dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"))
        self.n = 0

    def close(self):
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                self.proc.stdin.close()
                self.proc.wait(60)
        except (OSError, subprocess.TimeoutExpired):
            self.kill()
        finally:
            self.proc = None
            self.log.close()

    def kill(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
            try:
                os.killpg(self.proc.pid, sig)
                self.proc.wait(wait)
                break
            except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
                continue

    def run(self, j, plan, work: Path, out_dir: Path, t_batch: float, lock_fd=None) -> dict:
        """One line: request it, wait for it with the usual progress lines, cut it like a single run's WAV."""
        h = self.h
        jid = j["id"]
        log, wav = work / f"{jid}.log", work / f"{jid}.wav"
        argv = self.argv(plan, wav)
        # what a single run of this line would execute (the worker runs the same argument list)
        (work / f"{jid}.cmd.json").write_text(json.dumps(["/usr/bin/time", "-l", str(h.PY),
                                                          str(h.ENGINE / "scripts" / "generate.py")] + argv,
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
        if self.alive() and self.model != plan.get("model"):   # it refuses a line on other weights than the ones it holds
            self.close()
        if not self.alive():
            self.start(work, lock_fd)
            self.model = plan.get("model")
        t0 = time.time()
        reply = None
        try:
            self.proc.stdin.write(json.dumps({"argv": argv, "log": str(log)}, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            self.n += 1
            while reply is None:
                ready, _, _ = select.select([self.proc.stdout], [], [], 10)
                if ready:
                    line = self.proc.stdout.readline()
                    if not line:          # the worker is gone: this line failed, the next one starts a new worker
                        break
                    reply = json.loads(line)
                else:
                    h.say(f"…{(time.time() - t_batch) / 60:.1f} 分鐘　正在做：{jid}（{h.last_status(log) or '載入中'}）")
        except BrokenPipeError:
            reply = None
        except BaseException:
            self.kill()
            raise
        if reply is None:
            self.kill()
            self.proc = None
            self.log.close()
            rc = -1
            if not log.is_file():
                log.write_text("the engine worker stopped before this line finished\n", encoding="utf-8")
        else:
            rc = int(reply.get("rc", 1))
            if reply.get("refused"):
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(f"worker refused the request: {reply['refused']}\n")
        res = h.tts_result(j, plan, SimpleNamespace(returncode=rc), log, wav, out_dir, t0)
        if res.get("status") == "done":
            res["engine_process"] = f"worker line {self.n}"
        return res


# ---------------------------------------------------------------- AdaLN cache for every job shape

def warm_cache(h) -> int:
    """Build the AdaLN cache entries of every timestep table tts, drive_audio and Ref2VA clips use, with tiny clips.
    Ref2VA has two: pictures only (8 timesteps), and with reference sound (9: a voice, a video with sound, or the
    clip an extend continues; measured 2026-12-21, those three load the same entry)."""
    import tempfile

    ff = h.ffmpeg_exe()
    if not ff:
        h.say("❌ 沒有 ffmpeg")
        return 1
    tmp = Path(tempfile.mkdtemp(prefix="h3mac-warm-"))
    voice, pic = tmp / "voice.wav", tmp / "pic.png"
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:duration=2:sample_rate=32000",
                    "-ac", "2", str(voice)], check=True)
    subprocess.run([ff, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=480x864:rate=1", "-frames:v", "1",
                    str(pic)], check=True)
    line = ("subject_definitions:\n<Subject 1> is an adult woman.\n\ndetailed_description:\n"
            "[Shot 1] <Subject 1> (S1) speaks calmly, <d>[Mandarin] 今天的天氣很好。</d>\n")
    jobs = [("tts", {"id": "warm_tts", "type": "tts", "seed": 1, "prompt": line}),
            ("tts + voice", {"id": "warm_voice", "type": "tts", "seed": 1, "voices": [voice.name],
                             "prompt": line.replace("adult woman.", "adult woman.\n<Audio 1> is the voice-timbre "
                                                    "reference for <Subject 1> (S1).")}),
            ("drive", {"id": "warm_drive", "type": "video", "mode": "text", "aspect": "9:16", "resolution": "480P",
                       "seed": 1, "drive_audio": voice.name, "prompt": "A woman speaks <Audio 1> to the camera."}),
            ("drive + picture", {"id": "warm_drive_pic", "type": "video", "mode": "ref", "aspect": "9:16",
                                 "resolution": "480P", "seed": 1, "inputs": [pic.name], "drive_audio": voice.name,
                                 "prompt": "@圖片1 speaks @音訊1 to the camera."}),
            ("Ref2VA", {"id": "warm_ref", "type": "video", "mode": "ref", "aspect": "9:16", "resolution": "480P",
                        "seed": 1, "inputs": [pic.name], "prompt": "@圖片1 waves at the camera."}),
            ("Ref2VA + voice", {"id": "warm_ref_voice", "type": "video", "mode": "ref", "aspect": "9:16",
                                "resolution": "480P", "seed": 1, "inputs": [pic.name, voice.name],
                                "prompt": "@圖片1 says hello in the voice of @音訊1."})]
    bad = 0
    for name, job in jobs:
        plan = h.plan_job(job, "preview", base=tmp, batch_ids=[job["id"]])
        if "skip" in plan or plan.get("deferred"):
            h.say(f"⏭️ {name}：{plan.get('skip') or '還不能規劃'}")
            continue
        plan["profile_name"] = "preview"
        # the timestep table does not depend on the canvas or the length: the smallest clip builds the same entry
        plan.update(width=32, height=32, seconds=2.0)
        out = tmp / (job["id"] + (".wav" if job["type"] == "tts" else ".mp4"))
        cmd = h.engine_cmd(plan, out, tmp / f"{job['id']}.profile.json")
        cmd[cmd.index("--duration") + 1] = "2"
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        cache = [x.strip() for x in (r.stdout + r.stderr).splitlines() if "adaln cache:" in x]
        ok = r.returncode == 0
        bad += not ok
        h.say(f"{'✅' if ok else '❌'} {name}：{time.time() - t0:.0f} 秒，{cache[0] if cache else '沒有 AdaLN 快取那行'}")
    return 1 if bad else 0


# ---------------------------------------------------------------- Ref2VA W8A8 store (>= 128 GB Macs; H3MAC_REF_W8A8)
# The Ref2VA DiT's four big projections per block as W8A8 (int8 weights after a Hadamard rotation, int8 activations
# per token at run time), built from the BF16 DiT with the engine's scripts/convert_int8_w8a8.py (44 s, 18 GB).
# M5 Ultra 256 GB, against BF16 at the same seeds: drive SyncNet mean 4.89 vs 5.10 (4-bit 4.66), sharpness on par,
# PSNR 24-32 dB to BF16 (4-bit 20.5-21.8); a stock picture + voice clip SyncNet 7.07 vs 7.09; voice lines CER 0,
# DNSMOS SIG 3.33 vs 3.20, voice 0.990 similar to BF16's (4-bit 0.935). Time: drive 55 s vs 63 s, stock Ref2VA
# 125 s vs 136 s, a voice line 6.0 s vs 7.25 s (4-bit 6.1 s). M6 24 GB, streamed: drive 277 s vs 405 s (SyncNet 6.33
# vs 6.05), stock picture + voice clip 388 s vs 479 s; a voice line 24.8 s streamed / 21.1 s with 8 GB of blocks kept,
# against 15.2 s for the 4-bit DiT, so a 24 GB Mac keeps the 4-bit DiT for voice lines. The block files of the M6 build
# are identical to the M5 Ultra build. On by default wherever the store is built; H3MAC_REF_W8A8=1 / 0 forces it.
REF_W8A8_NAME = "MiniMax-H3-Ref2VA-W8A8"
REF_W8A8_RESIDENT = {"min_total_gb": 128, "resident_gb": 24, "memory_limit_gb": 32}


def ref_w8a8_dir(h) -> Path:
    return h.MODELS / REF_W8A8_NAME


def ref_w8a8_manifest(h) -> Path:
    return h.MAC / "ref2va-w8a8.sha256"


def ref_w8a8_ready(h) -> bool:
    """The store is complete: its w8a8_manifest.json and every block file the skill's manifest names."""
    d, m = ref_w8a8_dir(h), ref_w8a8_manifest(h)
    return m.is_file() and (d / "w8a8_manifest.json").is_file() and all((d / rel).is_file() for rel in h.read_manifest(m))


def ref_w8a8_wanted(h) -> bool:
    """H3MAC_REF_W8A8=1 / 0 decides; unset, it is wanted (faster on the M6 and the M5 Ultra; voice lines use it only on a
    Mac with the memory to keep its blocks, see engine_cmd)."""
    forced = os.environ.get("H3MAC_REF_W8A8")
    if forced in ("0", "1"):
        return forced == "1"
    return True


def ref_w8a8_on(h) -> bool:
    return bool(h.set_dir("w8a8")) or ref_w8a8_wanted(h) and ref_w8a8_ready(h)


def big_mac(h) -> bool:
    return (h.total_memory_gb() or 0) >= REF_W8A8_RESIDENT["min_total_gb"]


def w8a8_args(h) -> list[str]:
    return ["--w8a8-weights", str(h.set_dir("w8a8") or ref_w8a8_dir(h)), "--w8a8-prefetch"]


def weights_label(h, base: str, argv) -> str:
    """results.json "weights" of a job on the Ref2VA DiT (Ref2VA video, drive_audio, tts), read off the engine
    command it ran: W8A8 projections, the 4-bit DiT, or the BF16 DiT streamed (base)."""
    argv = [str(a) for a in argv]
    if "--w8a8-weights" in argv:
        return base.replace("BF16 streamed", "BF16 with W8A8 projections built here")
    if "--transformer" in argv and argv[argv.index("--transformer") + 1] == str(h.TTS_Q4):
        return base.replace("BF16 streamed", "4-bit built here")
    return base


def build_ref_w8a8(h):
    """setup: build the store from the BF16 Ref2VA DiT, then check every block file against mac/ref2va-w8a8.sha256;
    on a mismatch it is removed and Ref2VA jobs keep the BF16 projections."""
    if not ref_w8a8_wanted(h):
        h.say("   W8A8（Ref2VA）關掉了（H3MAC_REF_W8A8=0）")
        return
    if ref_w8a8_ready(h):
        h.say("   已經有了")
        return
    if not h.ref_ready():
        h.say("   先要有 Ref2VA DiT，這次跳過")
        return
    h.licence()
    d = ref_w8a8_dir(h)
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    if not h.room_for(h.FAST_W8A8_GB, "Ref2VA 照樣用 BF16"):  # as large as the other store
        return
    h.sh([h.PY, h.ENGINE / "scripts" / "convert_int8_w8a8.py", "--transformer", h.REF_TRANSFORMER, "--out", d])
    manifest = h.read_manifest(ref_w8a8_manifest(h))
    bad = h.tree_mismatches(d, manifest)
    if bad:
        shutil.rmtree(d, ignore_errors=True)
        h.say(f"   ⚠️ W8A8 檔案和 {ref_w8a8_manifest(h).name} 對不上（{', '.join(bad[:3])}），已刪掉：Ref2VA 照樣用 BF16")
    else:
        h.say(f"   {len(manifest)} 個區塊檔 sha256 相符")
