# -*- coding: utf-8 -*-
"""Mac mode: the same manifests as h3run.py / h3local.py, generated on this Apple Silicon Mac with MLX.

No Colab, no ComfyUI, no NVIDIA. The engine is minimax-h3-mac (Argus-AiTeam, Apache-2.0): MiniMax-H3 FL2VA
with the Argus calibrated INT8 DiT, a 4-bit streamed text encoder and the native MLX Turbo v4 LoRA, streamed
block by block so a 24 GB Mac can run it. Start it through h3mac.sh (it brings uv and Python 3.12; a Mac
without Xcode's command line tools has no working python3 or git).

  sh h3mac.sh check                         engine, weights, ffmpeg, free memory and disk
  sh h3mac.sh setup [--accept-license]      accept the model licence, then install / download what is missing
                                            (idempotent; ~205 GB of downloads once, ~290 GB on disk)
                    [--model v3]            and make this community model set as well (see "model sets" below)
  sh h3mac.sh run <manifest.json> [--confirmed] [--force] [--profile preview|quality]
  sh h3mac.sh caps                          what this install generates (JSON, file checks only)
  sh h3mac.sh plan <manifest.json> [--profile preview|quality]   what run would do (JSON; nothing is generated)
  sh h3mac.sh ui [--port N] [--lan] [--open]  local web UI (127.0.0.1; --lan: token + QR for your own phone)
  sh h3mac.sh mcp                           MCP server on stdio (caps, check, plan, run, status, cancel, results)

What runs here: video jobs with mode "ref" (Ref2VA: pictures, videos and audio clips as references, @圖片N /
@影片N / @音訊N), "extend" (continue an earlier clip, joined back onto it), "text", and "frames" (first and/or last
keyframe: I2VA / FL2VA / L2VA); video jobs with drive_audio (the recording locked into the clip, the picture made to
match it); tts jobs (a voice line from H3 on a 32x32 canvas, only the sound decoded, up to 3 voices).
Image jobs (P-Image-OSS: text-to-image, or an edit of picture 1 with up to 8 pictures; an image's @id can feed a later
job's first / last / inputs). Nothing is silently changed: anything the engine cannot honour is a skip or a warning.
Everything lives under ~/h3 (H3MAC_HOME): engine, models, ffmpeg.
"""
import argparse
import array
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent
sys.path.insert(0, str(SKILL / "remote"))
sys.path.insert(0, str(HERE))
import h3graph as G                                                        # noqa: E402  sizes, seeds
from h3run import FIELDS, load_manifest, skip_finished                    # noqa: E402  same schema checks
from h3mac_speech import subtitles_wanted, without_speech                 # noqa: E402  which words of a prompt are spoken
import h3license                                                           # noqa: E402  model licence gate
import h3mac_models as M                                                   # noqa: E402  model sets

HOME = Path(os.environ.get("H3MAC_HOME", "~/h3")).expanduser()
ENGINE = HOME / "minimax-h3-mac"
PY = ENGINE / ".venv" / "bin" / "python"
MODELS = HOME / "models"
TOOLS = HOME / "tools"
FFMPEG = HOME / "bin" / "ffmpeg"
LOCK = HOME / "run.lock"
LICENSE_TEXT = HOME / "models" / "MiniMax-H3" / "LICENSE"  # the MiniMax H3 Community License, pinned revision

# ---------------------------------------------------------------- pinned engine, weights, ffmpeg
# mac/engine.json pins the engine: the upstream commit (fetched as a tarball, no git needed), the fork commit our
# patches come from (mac/engine-patches/, `git format-patch`), and mac/engine-manifest.sha256 = every file of that
# fork commit. setup rebuilds the fork tree from tarball + patches and refuses it unless every hash matches.
MAC = SKILL / "mac"
PIN = json.loads((MAC / "engine.json").read_text(encoding="utf-8"))
ENGINE_REPO, ENGINE_BASE, ENGINE_COMMIT = PIN["repo"], PIN["base"], PIN["fork_commit"]
ENGINE_TARBALL_SHA256 = PIN["tarball_sha256"]
PATCHES = MAC / "engine-patches"
ENGINE_MANIFEST = MAC / "engine-manifest.sha256"
FFMPEG_PKG = "imageio-ffmpeg==0.8.2"       # static ffmpeg 9.0 with libx264 + aac (no ffprobe)
H3 = "MiniMaxAI/MiniMax-H3"
ASSETS = [  # (folder under models/, repo, revision, include patterns, files that must exist)
    ("MiniMax-H3", H3, "12253298adb81e36757eabebb81d2ba1c0cc70cc",
     ["FL2VA/model_index.json", "FL2VA/tokenizer/*", "FL2VA/processor/*", "FL2VA/text_encoder/*",
      "FL2VA/video_vae/*", "FL2VA/audio_vae/*"],
     ["FL2VA/model_index.json", "FL2VA/tokenizer/tokenizer.json", "FL2VA/processor/preprocessor_config.json",
      "FL2VA/text_encoder/model.safetensors.index.json", "FL2VA/video_vae/config.json", "FL2VA/audio_vae/config.json"]),
    ("MiniMax-H3-MLX-Argus-Calibrated-INT8", "water1234/MiniMax-H3-MLX-Argus-Calibrated-INT8",
     "70505b09c80e298e684d798d8e0f946937dcfad4", None,
     ["config.json", "quant_config.json", "model.safetensors.index.json"]),
    ("MiniMax-H3-Turbo-v4-step600-EMA-MLX", "water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX",
     "9771f9c606a50671bb94ee57191461602f02d1fc", ["*.json", "shards/*"],  # turbo_lora.safetensors is not read
     ["conversion_manifest.json", "adapter.safetensors.index.json"]),
]
BF16_TE = MODELS / "MiniMax-H3" / "FL2VA" / "text_encoder"
TE4 = "MiniMax-H3-MLX-TextEncoder-4bit"  # built here from the BF16 text encoder (50 layers, 4-bit, group 64)
WEIGHTS = "MiniMax-H3 FL2VA (MiniMax) + Argus calibrated INT8 DiT + 4-bit text encoder + Turbo v4 step600 EMA (MLX)"

# ---------------------------------------------------------------- profiles (measured on a Mac mini M6 24 GB, see localguide.md)
# steps = sigma grid points; DiT forwards (NFE) = steps - 1. The Turbo v4 LoRA is made for 4-8 NFE: preview is its
# minimum (4), quality its top (8); 3 NFE showed fur artifacts, 12 NFE no visible gain for +43 % time. Block cache
# stays off: with 4 NFE it broke the clip (noise, tonal audio bands), with 8 NFE it changed the clip (PSNR 16 dB vs
# the exact run). Group size, memory limit 12-19 GB and the guard made no measurable difference; the guard stays on.
# Everything is passed to the engine explicitly so its own --profile presets never leak in.
PROFILES = {
    "preview": {"steps": 5, "block_cache": False, "group": 1, "memory_limit_gb": 16.0, "guard": True,
                "vae": "bfloat16", "resolution": "480P"},
    "quality": {"steps": 9, "block_cache": False, "group": 1, "memory_limit_gb": 16.0, "guard": True,
                "vae": "bfloat16", "resolution": "480P"},
}
# measured at 864x480 (480P 16:9), 5 s = 124 frames = 14,985 packed video rows: 92.5 s per DiT forward; the fixed
# part of a job (text encoder, loads, bfloat16 VAE decode, mux) is about 120 s. The estimate scales the forward by
# rows^1.45 (768x448 measured 70 s, i.e. attention grows faster than linear) and the fixed part by pixels x frames.
MEASURED = {"tokens": 37 * 15 * 27, "s_per_nfe": 92.5, "fixed_s": 120.0, "pixel_frames": 864 * 480 * 124, "power": 1.45}
# The same for text, keyframe and reference-picture clips with the fast path's switches (faster_estimate_s): True = up to the
# 480P area, with the int8 parts, False = larger, with the bit-identical switches and the exact decode. M6 24 GB, 2026-12-22, one run each,
# measured engine time and the estimate without RUNNER_S: quality text 415 / 415 s, first frame 244 / 245, first + last
# 266 / 268, one reference picture 267 / 268, nine 484 / 491, 480P text for 10 s 644 / 647, 720P text 1002 / 1002.
MEASURED_FASTER = {True: {"s_per_nfe": 48.4, "fixed_s": 28.0, "power": 1.68},
                   False: {"s_per_nfe": 68.2, "fixed_s": 74.3, "power": 1.45}}
# Larger text and keyframe clips since 2026-12-24, with the W8A8 store and INT8_DECODE. Not measured as a whole: put together from
# the full forward (168.3 s) and the rest (79.1 s) of a 720P clip of 5 s on the fast path.
MEASURED_LARGE_INT8 = {"s_per_nfe": 45.7, "fixed_s": 36.4, "power": 1.68}
# INT8_DECODE instead of the exact decode, seconds per MEASURED["pixel_frames"] (M6, 39 frames): 37 at 480x864, 30 at 1280x704
INT8_DECODE_SAVES_S = 32.0
PICTURE_FIXED_S = 5.0    # each keyframe or reference picture: vision tower, float32 VAE encode
REF_NFE_FACTOR = 1.11    # a forward of the Ref2VA DiT (W8A8 store) against the FL2VA DiT's at the same number of rows
RUNNER_S = 7.0           # a job around the engine: planning, checks, copies (4-10 s on three jobs of a 24 GB M6)
# Clips and voice lines on the chips they were timed on: seconds = a + b times the estimate for the 24 GB M6 (here_s). M5 Ultra
# 256 GB, engine v0.4.0, 2026-12-27, whole jobs, estimate / measured: text 5 s 29 / 28, 10 s 69 / 67, 720P 84 / 84, quick 20 / 21,
# first picture 33 / 35, 10 s 106 / 105, reference picture 53 / 51, lip-sync 45 / 45, extension 71 / 72, voice line 7 / 7. A second
# round that day: quick 20 / 18, lip-sync of 3 s 25 / 28, voice line 7 / 5. Too low there: the first clip after an install, which
# builds caches (29 / 37), and H3MAC_FAST_PATH=0 (91 / 119). Pictures have their own numbers (IMAGE_STEP_FIT).
CHIP_TIMES = {"Apple M6": (0.0, 1.0), "Apple M5 Ultra": (4.0, 0.178)}
# Keyframes (mode "frames"): the streamed text encoder takes the vision tower from the BF16 text_encoder; the
# language layers stay 4-bit (same frames, same frame-0 PSNR as BF16, 2 GB lower peak). Keyframes add ~25 s
# (vision tower + float32 VAE encode before the DiT) and 405 conditioning rows per keyframe at 480P.
# Fast path for the preview profile: the sound first with the 4-step LoRA (fast_sound), then the picture with the two-step pDMD
# LoRA, both forwards on the full canvas; W8A8 projections and the bit-identical speed switches. Only for what was looked at
# (fast_clip): text up to the 720P area, any shape. Seconds of the engine, 2026-12-24, against 4 NFE with the same switches:
# M6 24 GB 480P 5 s 136 (222 by MEASURED_FASTER), 10 s 346 (644), 720P 5 s 427 (1002, without the W8A8 store); M5 Ultra 480P
# 5 s 30 (45), 10 s 70 (115), 720P 5 s 85 (143). Anything else (pictures, references, longer clips) keeps the 4-NFE preview.
# Not for a first picture: the two-step LoRA draws its own, longer and harder face instead of the picture's. Likeness to the
# picture (cosine of face vectors, mean over the clip) with Singularity V3, same seeds, four steps against two at 0.7: 5 s
# 0.66 / 0.54, 10 s 0.55 / 0.45.
# Off when the pDMD LoRA or the W8A8 store is missing (setup makes both, build_fast_weights), or with H3MAC_FAST_PATH=0.
FAST_LORA = "pdmd/2nfe/lora_model_0.safetensors"
FAST_LORA_ASSET = ("pdmd/2nfe", "pdmd2026/pdmd_2NFE_lora", "3bc1bf125da77483a5d7819dae6b745b0404dadf",
                   ["lora_model_0.safetensors"], ["lora_model_0.safetensors"])
FAST_LORA_SHA256 = "3179e630c3fbd96b9ad7aec3a54fe23fa0ddc63e4afb64607f10cdb3d05c862a"
FAST_W8A8 = "H3-W8A8-hadamard"
FAST_W8A8_MANIFEST = MAC / "fl2va-w8a8.sha256"  # the 50 block files
FAST_W8A8_GB = 20  # 19.3 GB, written beside the store and renamed when every file is right
REF_DOWNLOAD_GB = 78  # the Ref2VA DiT and the three LoRAs, downloaded and converted, which setup makes right after that
# The first forward runs on the full canvas like the second one, which goes on with its noise (--draft-carry-noise; the sizes are
# the same, so nothing is made larger). Every smaller first canvas left its marks, on the same seeds that are clean without one:
# 448x256 with new noise dark strokes and specks on faces in dark, flickering light; 576x320 with the draft's noise small black
# dots like moles, up to ten on a face in a bright shop; at 720P 864x480 white and black dots on pillars, window frames, a jacket.
# An engine without --draft-carry-noise keeps the old draft (fast_draft).
# And the two-step LoRA only at part of its strength (FAST_LORA_SCALE): at full strength it draws skin too hard. In a bright shop,
# the worst scene found, a face had up to eight dots at 1.0 (more in 10 s than in 5 s), up to four at 0.85, none at 0.7.
FAST_LORA_SCALE = "0.7"
FAST_DRAFT_OLD = {(864, 480): "448x256", (480, 864): "256x448"}
# "steps" in a job: how often the DiT runs over a text clip, which every text here calls steps ("steps" of a plan and of results.json
# counts one more, "nfe" is this number). 2: the fast path; 4: the standard way, which a preview takes where the fast path is not
# good or its weights are missing; 8: the quality level.
STEPS = (2, 4, 8)
QUICK_ONLY = "quick: true 只用在純文字、480P 的 16:9 或 9:16、5 秒的 preview：這一段照平常的做法"
# "quick": true in a job asks for the recipe from before: the small draft, the LoRA at full strength, the sound from the two steps
# plus one more forward of its own (the engine's --preset fast-24gb). For a first look at a scene: about a third less time (engine,
# medians of three taken in turn: M6 24 GB 84.5 s against 131.8, M5 Ultra 19.1 against 27.7), with the dots, the rumble and the
# subtitles described here. Only for what it was measured with, 5 s of text at 480P in 16:9 or 9:16; elsewhere a warning (plan_job).
CARRY_NOISE = ["--draft-upsample", "dct", "--draft-carry-noise"]
# The two-step LoRA's own sound had a rumble below 150 Hz, and in 10 s clips it added or lost words. So the 4-step LoRA makes the
# sound first, next to a 160x96 video that is dropped, and the picture follows it. An engine without --sound-lora gives the
# two-step sound one more forward, as before, and takes the fast path only for 5 s of text at 480P.
SOUND_FIRST = "--sound-lora"
SOUND_STEPS = 4
SOUND_CANVAS = (160, 96)
TURBO_LORA = "MiniMax-H3-Turbo-v4-step600-EMA-MLX"
# Which clips: frames from 5 to 10 s (in a 15 s clip a face had dark dots and strokes), the short side at least that of 480P,
# at most the area of 720P. Every shape in between was looked at: 1:1, 4:3, 3:4, 21:9.
FAST_FRAMES = (124, 243)
FAST_MIN_SIDE = 480
FAST_MAX_PIXELS = 1280 * 704
# Seconds of a job on the fast path (fast_estimate_s), M6 24 GB, fitted to the 24 forwards of four clips on 2026-12-24: a forward
# of N rows takes 1.88 + 9.456e-4 N + 1.3032e-7 N^2 (1,032 rows 2.7-4.1, 7,137 17.2, 15,462 48.7, 30,037 141.5, 33,037 168.3).
# The rest grows with the pixels, from 24.5 at MEASURED["pixel_frames"]; above the 480P area (True: up to it) the decode has the
# exact decode's tiles. 720P, 5 s: 427.0 and 439.5 s measured, 449 from here. 720P, 10 s has 64,237 rows:
# 1,475 s against 1,380 from here, once, at low priority beside another job (2026-12-27, peak 18.9 GB), so the fit stays as it is.
FAST_FORWARD_S = (1.88, 9.456e-4, 1.3032e-7)
FAST_REST_S = {True: 24.5, False: 36.4}
FAST_TIMED_ROWS = 32560  # 720P, 5 s: the largest picture in the fit (tokens_for); a longer clip on a small Mac comes with a warning
# one int8 GEMM tile for the fast path's W8A8 projections (engine --w8a8-tile, same output bits): M6, fox fast path,
# interleaved: 95.8 s median -> 92.6 s, mp4 259629a7 / wav 4255ecff unchanged. Not for pictures: a 2K picture
# was slower with it (8.84 -> 9.6 s per forward).
FAST_W8A8_TILE = "128/64/4/2"
# the DiT's fc2 (K = 14,336) as 2 K-slices plus one exact reduction (engine --w8a8-fc2-split-k, same output bits):
# M6 fox fast + tile 92.15 -> 90.22 s median (n=3 interleaved; the profile shows fc2 about -1.5 s per clip, within the
# run-to-run spread, so no new multiple is claimed), mp4 259629a7 / wav 4255ecff unchanged; M5 Ultra neutral.
FAST_FC2_SPLIT_K = "2"
# five engine switches that change only how the same numbers are computed (same output bits on the M6 and the M5 Ultra): a small
# draft forward's attention in one SDPA call (one head per call stays from 8,000 rows, where it is faster on the M6), no
# extra sync after each video VAE decoder block, and three W8A8 fusions (the block's gated residual in the out / fc2 GEMM
# epilogue, the LoRA SwiGLU and the AdaLN affine inside the next projection's rotate-and-quantize). Fast path, fox clip,
# interleaved n=3, 2026-12-21: M5 Ultra 25.09 -> 23.32 s median; M6 24 GB 89.49 -> 89.03 s, peak 8.97 -> 8.63 GB.
FAST_EXACT_SWITCHES = ["--sdpa-serial-heads-min-rows", "8000", "--video-vae-no-block-eval", "--w8a8-fused-residual",
                       "--w8a8-fused-swiglu-quant", "--w8a8-fused-adaln-quant"]
FAST_WEIGHTS = "MiniMax-H3 FL2VA + Argus calibrated INT8 DiT (W8A8 store) + 4-bit text encoder + pDMD 2-NFE LoRA"
# The two-step LoRA's options: two forwards, on the schedules it was made for.
# Not for lip-sync clips (drive_audio): on the Ref2VA DiT mouths followed the recording as well as in four steps, but with a
# picture of the person the face came out harder, darker and less like it, and without one there were garbled subtitles and
# dark dots.
TWO_STEP = ["--turbo-lora-alpha", "128", "--sigma-shift-video", "12", "--sigma-shift-audio", "6"]
# Clips of four forwards with a first or last picture draw the first one on a canvas of about 2/3 of the sides (small_start).
# What is where is decided there; the others draw the details on the clip's own canvas. The change of size is a fitted one
# ("learned"): a latent cell holds where in its 16x16 pixels an edge runs, and resampling the cells puts thin second outlines
# next to window frames and shelves. The table alone leaves a clip softer from second to second; the engine corrects it by the
# clip's own first or last picture. Same LoRA, same steps, same sound. H3MAC_SMALL_START=0 turns off only this.
# Not without such a picture: a clip from text gets a plainer composition, reference pictures and lip-sync clips a face less like
# the person's (mean likeness .80 -> .74 and .62 -> .55).
# Only the first forward: H3 likes to burn a spoken line in as a subtitle, it does so in the second one, and letters do not survive the enlargement.
# With two small forwards one scene with a spoken line had a garbled second line in three seeds of seven and white strokes over the face in one, and a
# silent one, its prompt without a word about words, a garbled subtitle in one seed of six. With one the same seeds had neither.
SMALL_START = ["--draft-upsample", "learned", "--draft-carry-noise"]
SMALL_START_STEPS = 1
SMALL_START_SIDES = (2, 3)
SMALL_START_REACH = 0.05  # how far the sides may be off that ratio: the engine's own limit (latent_resize.LEARNED_REACH)
# With a first picture alone the preview runs in three forwards, with the four-step LoRA lightx2v trained for first and last pictures
# (v1.3, 768p; setup converts it) in place of Turbo v4. The noise levels are given one by one: on the grid of its own shift, 6, a waving hand
# turned orange-red (the first jump too long), on that of 12 the picture was 10-20 % softer (the last one too long). At .973 the
# first forward leaves the picture as noisy as with Turbo v4. A last level below .75 is sharper but glues the fingers of a waving
# hand together; --sharpen makes up for the 8-23 % less detail.
# Three forwards alone are not safe for letters: one clip in six of a scene with a spoken line had it garbled across the mouth, in
# four forwards none. So a clip in which somebody speaks makes its sound first, as the fast path does, and the picture is then
# made from the prompt without the spoken words (h3mac_speech): it cannot write what it was never given, and the mouth follows the
# sound. Where the prompt wants subtitles, or it is not clear whether a quote is spoken, the clip takes the four forwards.
# Up to PICTURE_TURBO_SECONDS only: of four clips of 10 s one had a half transparent hand that comes into the picture, the same
# seeds in four forwards none.
# Never with a last picture: in three forwards a waving hand turned orange-red, beside a first picture in 4 clips of 5 (in four
# forwards in none), alone in 3 of 3.
# Without the LoRA, with an engine without these switches or with H3MAC_PICTURE_TURBO=0: four forwards with Turbo v4.
PICTURE_TURBO = "MiniMax-H3-FL2V-Turbo-4step-v1.3-768p-MLX"
PICTURE_TURBO_LABEL = "FL2V Turbo 4-step v1.3 768p (lightx2v, MLX)"
PICTURE_TURBO_SOURCE = {"repo": "lightx2v/Minimax-h3-Turbo", "revision": "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
                        "file": "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
                        "sha256": "70103fd0d80a947ed4e7fe6f88915863d54ef22c5cab03bd5d2fd649385ffe1e"}
PICTURE_SWITCHES = ["--sigmas-video", "1,0.973,0.75", "--sharpen", "0.15"]
PICTURE_STEPS = 4  # sigma points, as everywhere: three forwards
PICTURE_TURBO_SECONDS = 5.5
# Another prompt for the picture's forwards, the sound from the main one. The fast path has its sound first anyway and uses it too:
# H3 burns a spoken line in as a subtitle, now and then with wrong characters, and nothing in the prompt prevents it.
PICTURE_PROMPT = "--picture-prompt"
# Clean in every 5 s clip looked at; of 10 s clips with four lines to say, from text and from a picture, one each had faint letters
# that the picture made up from the sound, worse than the subtitle with the right words.
PICTURE_PROMPT_SECONDS = 5.5
# A picture that is the last frame of an earlier clip ("from_clip": true in the job) gets twice the correction: H3 draws on from the
# softness it is given, and it adds up. In two chains of three clips the second and third had 82-89 and 62-68 % of the detail
# of the same chain in four forwards; with this much 95-102 and 87-91 %.
FROM_CLIP_SHARPEN = "0.3"
CACHE = HOME / "cache"

# ---------------------------------------------------------------- model sets
# Which weights a job runs on: "model" in the job, else at the top of the manifest, else H3MAC_MODEL for the whole install, else
# "official", what setup installs. Any other name is a set of community models the user made on this Mac (h3mac_models, the engine's
# docs/community-models.md). Planning, the engine's command and the labels work inside using_model(), and whatever names a DiT, a
# store or a text encoder asks the functions here; a part the set does not have is the official one.
# A set's DiT has the same layout as MiniMax's Ref2VA DiT, so it makes every kind of clip and the voice lines. Its four big
# projections are only in its W8A8 store: no switch leaves that store out. Pictures are drawn on it too, with the LoRA that
# makes a picture model of H3 (image_on_set); a set without a DiT changes only their text encoder. The LoRAs and the steps are
# the official model's.
IN_USE = {"set": None}


def default_model():
    return os.environ.get("H3MAC_MODEL", "").strip() or M.OFFICIAL


def job_model(job):
    return job.get("model") or default_model()


@contextlib.contextmanager
def using_model(name):
    """The set (h3mac_models.read_set) that everything inside works with; None and "official": the official weights."""
    before = IN_USE["set"]
    IN_USE["set"] = None if name in (None, M.OFFICIAL) else M.read_set(MODELS, name)
    try:
        yield IN_USE["set"]
    finally:
        IN_USE["set"] = before


def set_dir(part):
    """The folder of this part of the set in use, or None: the official one."""
    return IN_USE["set"]["dirs"].get(part) if IN_USE["set"] else None


def text_dit():
    return set_dir("transformer") or MODELS / ASSETS[1][0]


def text_store():
    return set_dir("w8a8") or MODELS / FAST_W8A8


def ref_dit():
    return set_dir("transformer") or REF_TRANSFORMER


def text_encoder():
    return set_dir("text_encoder") or MODELS / TE4


def p_image():
    return set_dir("p-image") or IMAGE_DIR


# Said instead of `setup --model NAME` for every other name: the engine's script would refuse it, after all of setup had run.
ONLY_KNOWN = f"setup 會做的模型組只有 {'、'.join(M.KNOWN)}，自己的模型組要直接用引擎的 scripts/convert_community_model.py 做"


def not_whole(s, job=True):
    """Why no job runs on this set, for a person. job: said of a job, else of the install (check)."""
    how = (f"要做好這一組，跑 `sh h3mac.sh setup --model {s['name']}`（做好的部分不會重做）" if s["name"] in M.KNOWN else
           f"{ONLY_KNOWN}，請先確認名稱")
    return (f"模型組 {s['name']} 不能用：{'；'.join(s['problems'])}。" + ("這一段沒有生成，也沒有換成官方模型。" if job else "")
            + f"{how}；要用官方模型，寫 \"model\": \"official\"。")


def fast_parts_on():
    """H3MAC_FAST_PATH=0: no clip takes the fast path or any part of it; text, keyframe and reference clips run the
    commands they had before (tests/stock_argv_off.json)."""
    return os.environ.get("H3MAC_FAST_PATH", "1") != "0"


def int8_ready():
    """The W8A8 store of the DiT for text clips is complete (the engine would stop, or mix two paths, on one with missing
    blocks) and H3MAC_FAST_PATH is not 0."""
    return fast_parts_on() and (bool(set_dir("w8a8")) or not fast_w8a8_missing())


def fast_path_ready():
    return int8_ready() and (MODELS / FAST_LORA).is_file()


def fast_draft(width, height, quick=False):
    """The canvas of the fast path's first forward and how the second goes on from it, as this engine knows it."""
    if engine_knows(CARRY_NOISE[-1:]) and not quick:
        return ["--draft-resolution", f"{width}x{height}", *CARRY_NOISE]
    return ["--draft-resolution", FAST_DRAFT_OLD[(width, height)], "--draft-upsample", "bilinear"]


def fast_sound(quick=False):
    """The fast path's sound, as this engine can make it."""
    if engine_knows([SOUND_FIRST]) and not quick:
        return [SOUND_FIRST, str(MODELS / TURBO_LORA)]
    return ["--audio-extra-steps", "1", "--audio-extra-context", "none"]


def fast_clip(width, height, frames):
    """Whether the fast path is good for a text clip of this size with this engine."""
    if not engine_knows([CARRY_NOISE[-1], SOUND_FIRST]):
        return (width, height) in FAST_DRAFT_OLD and frames == 124
    return (FAST_FRAMES[0] <= frames <= FAST_FRAMES[1] and min(width, height) >= FAST_MIN_SIDE
            and width * height <= FAST_MAX_PIXELS)


def takes_fast_path(job, profile, p, width, height, frames):
    """Whether this text clip runs on the fast path. p: its settings (PROFILES)."""
    return (profile == "preview" and p["steps"] == PROFILES["preview"]["steps"] and job.get("fast") is not False
            and job.get("steps") in (None, 2) and fast_path_ready() and fast_clip(width, height, frames))


def steps_refused(job, profile):
    """Why "steps" of this job is not done, or None. A job that says two different things is refused, not guessed at."""
    if "steps" not in job:
        return None
    steps = job["steps"]
    if type(steps) is not int or steps not in STEPS:
        return "steps 只能寫 2、4 或 8（DiT 跑幾次）"
    if job.get("type") != "video" or job.get("mode") != "text" or job.get("drive_audio") or job.get("extend"):
        return "steps 只能用在純文字的影片（mode 是 text，沒有 drive_audio 和 extend）：請拿掉 steps"
    other = ('"fast": false（8 步）' if job.get("fast") is False and steps != 8 else
             '"fast": true（不用 8 步）' if job.get("fast") is True and steps == 8 else
             '"quick": true（2 步）' if job.get("quick") and steps != 2 else
             "quality（8 步）" if profile == "quality" and steps != 8 else None)
    return f"steps: {steps} 和 {other} 互相矛盾：請只留一個" if other else None


def picture_prompt(prompt, seconds):
    """The prompt of the picture's forwards when it is not the clip's own: somebody speaks, and the engine takes two."""
    if seconds > PICTURE_PROMPT_SECONDS or subtitles_wanted(prompt) or not engine_knows([SOUND_FIRST, PICTURE_PROMPT]):
        return None
    return without_speech(prompt)[0]


def picture_turbo_off():
    """The switch that keeps clips from a picture at four forwards, as text, or None."""
    return next((f"{name}=0" for name in ("H3MAC_FAST_PATH", "H3MAC_PICTURE_TURBO") if os.environ.get(name) == "0"), None)


def picture_turbo_wanted():
    """Whether clips from a first picture should run in three forwards here, if the LoRA is there."""
    return not picture_turbo_off() and engine_knows([*PICTURE_SWITCHES[::2], SOUND_FIRST, PICTURE_PROMPT])


def picture_turbo_fits(steps, pictures, seconds, prompt="", last=False):
    """Whether a clip with this many first and last pictures is one for three forwards, wherever the LoRA is; never with a last one
    (last)."""
    if last or not (pictures and steps == PROFILES["preview"]["steps"] and seconds <= PICTURE_TURBO_SECONDS and picture_turbo_wanted()):
        return False
    quiet, sure = without_speech(prompt)
    return sure and not (quiet and subtitles_wanted(prompt))


def picture_turbo(steps, pictures, seconds, prompt="", last=False):
    """Whether it runs in three forwards: it is such a clip and the LoRA made for them is there."""
    return picture_turbo_fits(steps, pictures, seconds, prompt, last) and adapter_ready(MODELS / PICTURE_TURBO)


def small_start(width, height, steps, pictures):
    """(width, height, forwards) of the smaller first canvas of a clip with this many first and last pictures, or None: all of its
    forwards on its own canvas."""
    if (not pictures or steps != PROFILES["preview"]["steps"] or not fast_parts_on() or os.environ.get("H3MAC_SMALL_START", "1") == "0"
            or not engine_knows(['"learned"'])):
        return None
    a, b = SMALL_START_SIDES
    small = tuple(int(side / 32 * a / b + 0.5) * 32 for side in (width, height))
    if any(abs(s * b / a / side - 1) > SMALL_START_REACH for s, side in zip(small, (width, height))):
        return None
    return (*small, SMALL_START_STEPS)


def forward_s(rows):
    """Seconds of one forward of this many rows with the W8A8 store (FAST_FORWARD_S)."""
    a, b, c = FAST_FORWARD_S
    return a + b * rows + c * rows * rows


def fast_estimate_s(width, height, seconds, quick=False):
    """Seconds of a job on the fast path: the sound's forwards, the picture's two, the rest."""
    draft = [int(x) for x in fast_draft(width, height, quick)[1].split("x")]
    other = 77 + 2 * round(seconds * 40)
    rows = [tokens_for(w, h, seconds) + other for w, h in (draft, (width, height))]
    sound = [tokens_for(*SOUND_CANVAS, seconds) + other] * SOUND_STEPS if engine_knows([SOUND_FIRST]) and not quick else [other]
    return (RUNNER_S + sum(forward_s(n) for n in (*sound, *rows))
            + FAST_REST_S[width * height <= INT8_MAX_PIXELS] * width * height * frames_for(seconds) / MEASURED["pixel_frames"])


def fast_switches(small=True):
    """The int8 video VAE decode (not bit-identical; small: a clip up to INT8_MAX_PIXELS, with the tighter tiles), its two disk
    caches and the fast path's bit-identical switches, for a command with the W8A8 store."""
    return ["--video-vae-cache-mb", "256", *(DRIVE_FAST_VAE if small else INT8_DECODE),
            "--video-vae-decoder-only", "--video-vae-param-cache", str(CACHE / "vae-param"),
            "--text-encoder-fast-stream", "--adaln-disk-cache", str(CACHE / "adaln"),
            "--lora-fused-qkv", "--sdpa-out-concat", "--lora-fused-swiglu", "--lora-fused-residual",
            "--adaln-affine-metal", "--w8a8-prefetch", "--dit-cache-mb", "6144", "--w8a8-tile", FAST_W8A8_TILE,
            "--w8a8-fc2-split-k", FAST_FC2_SPLIT_K, *FAST_EXACT_SWITCHES]


def engine_knows(flags):
    """The installed engine's video command line has every one of these switches."""
    cli = ENGINE / "minimax_h3_mlx" / "generate_cli.py"
    text = cli.read_text(encoding="utf-8") if cli.is_file() else ""
    return all(f in text for f in flags)


def own_sound_loudness():
    """LOUDNESS with its limit, for a clip off the fast path; nothing while the installed engine does not know the limit."""
    return LOUDNESS + LOUDNESS_MAX_GAIN if fast_parts_on() and engine_knows(LOUDNESS_MAX_GAIN[:1]) else []


# More switches with the same output, from engine v0.3.0 on (later_switches: none of them with an older engine, or with
# H3MAC_FAST_PATH=0). Checked on the M5 Ultra 256 GB: one 720P reference clip with LATER_DIT, LATER_W8A8, LATER_DECODE,
# LATER_SOUND, --stream-mux and --video-vae-gpu-post gave the same mp4 and wav (md5) as without them; the text fast path with
# all of its own was the engine's `--preset fast-24gb`, byte for byte, until its draft changed (fast_draft).
LATER_DIT = ["--lora-fused-qkv"]                       # one pass for the q/k/v LoRA adds, q/k norm, rotary and layout
LATER_W8A8 = ["--w8a8-tile", FAST_W8A8_TILE, "--w8a8-fc2-split-k", FAST_FC2_SPLIT_K, "--w8a8-fused-residual",
              "--w8a8-fused-swiglu-quant", "--w8a8-fused-adaln-quant"]  # what the fast path passes for its W8A8 store
LATER_DECODE = ["--video-vae-no-block-eval"]
LATER_SOUND = ["--audio-fast-activation"]              # the audio decoder's activations as Metal kernels (self-checked)
LATER_MUX = ["--stream-mux"]                           # ffmpeg takes each piece of the picture while the next one decodes
LATER_GPU_POST = ["--video-vae-gpu-post"]              # frames to uint8 on the GPU: only on the chips it was measured on
# The video decoder's own switches per chip, fast path only: checked with its decoder settings at 864x480, no others.
LATER_CHIP_DECODER = {
    "Apple M5 Ultra": ["--video-vae-batch-tiles", "4", "--video-vae-one-pass-kernels"],
    "Apple M6": ["--video-vae-one-pass-kernels", "--video-vae-gemm-tile",
                 "qkv:256/64/8/2,out:128/64/8/4,w1:256/64/8/2,w2:128/64/4/2"]}

# The video encoder may keep this much freed memory for its next tile (engine --video-vae-encode-cache-mb, same output; emptied
# before the DiT loads). A 5 s reference video at 480x864: M5 Ultra 93.4 -> 53.6 s, peak 5.4 -> 7.0 GB; one picture 1.0 ->
# 0.7 s. On a 24 GB Mac only next to ENCODE_MATMUL: there the plain convolutions are computation (22 frames: 55.2 s without,
# 54.0 s with 4 GB), the matrix products are not (13.7 s with 256 MB, 11.2 with 2,200).
ENCODE_CACHE = ["--video-vae-encode-cache-mb", "16384"]
ENCODE_CACHE_SMALL = ["--video-vae-encode-cache-mb", "2200"]
# Reference videos and the last frames of an extended clip are encoded with matrix products instead of convolutions: 22 frames
# at 480x864 on the M6 61 -> 12 s, peak 7.5 -> 6.1 GB. Not the same bits, but nearer to them (51 to 54 dB, three clips) than the
# noise that the encoder adds to its own result on purpose (40 to 45 dB); against the source both are equal to 0.01 dB. Clips
# that encode only pictures keep the exact one: it takes them a second.
ENCODE_MATMUL = ["--video-vae-encode-matmul"]


# An extension from the last frames: the new part starts up to 10 grey levels of 255 too bright and settles 1 to 6 below the
# source, a flash and a step at the join. The engine eases its first 1.5 s in from the source's last frame (0.3 s of CPU). The
# picture changes, so H3MAC_FAST_PATH=0, which gives the old commands, leaves it out. An extension from the latent stays within 2.
MATCH_TONE = ["--context-match-tone"]
# The new part of an extension comes out softer than the clip it goes on from: 0.52-0.57 of its detail (variance of the Laplacian)
# right after three joins. With this much of the finest detail added once more 0.70-0.76, without halos at 1:1. An extension
# from the saved end (--hold-tail) hardly loses any: there the engine takes over what the earlier clip was given.
EXTEND_SHARPEN = ["--sharpen", "0.3"]


def encodes_video(plan):
    """The clip has frames of a video to encode: a reference video, or the end of the clip it extends."""
    return bool(plan.get("ref_videos") or plan.get("extend_src") and not plan.get("hold_tail"))


def encoder_switches(plan):
    """ENCODE_MATMUL for a clip that encodes a video, and the encoder's cache: ENCODE_CACHE on a Mac with the memory, for a
    clip that encodes anything, else the small one next to ENCODE_MATMUL. Each only with an engine that knows it."""
    import h3mac_audio as A
    if not fast_parts_on():
        return []
    matmul = ENCODE_MATMUL if encodes_video(plan) and engine_knows(ENCODE_MATMUL) else []
    cache = []
    if engine_knows(ENCODE_CACHE[:1]):
        if A.big_mac(sys.modules[__name__]):
            encodes = any(plan.get(k) for k in ("images", "ref_images", "ref_videos", "extend_src"))
            cache = ENCODE_CACHE if encodes else []
        elif matmul:
            cache = ENCODE_CACHE_SMALL
    return cache + matmul


def later_switches(cmd, plan):
    """The LATER_ switches this finished command can use and does not have yet; a voice line only the sound's."""
    every = [LATER_DIT, LATER_W8A8, LATER_DECODE, LATER_SOUND, LATER_MUX, LATER_GPU_POST, *LATER_CHIP_DECODER.values()]
    if not fast_parts_on() or not engine_knows([f for group in every for f in group if f.startswith("--")]):
        return []
    if "--audio-only" in cmd:
        return list(LATER_SOUND)
    chip, more = chip_name(), []
    if "--lora-fused-residual" in cmd:
        for group in (LATER_DIT, LATER_W8A8 if "--w8a8-weights" in cmd else []):
            more += group if group and group[0] not in cmd else []
    if LATER_DECODE[0] not in cmd:
        more += LATER_DECODE
    if chip in LATER_CHIP_DECODER:
        more += LATER_GPU_POST
    if "--drive-audio" not in cmd:                       # a locked recording is not decoded: it is the clip's sound
        more += LATER_SOUND + ([] if plan.get("extend_src") else LATER_MUX)  # an extension's head is cut before the mux
    if plan.get("fast_path") and small_canvas(plan):
        more += LATER_CHIP_DECODER.get(chip, [])
    if plan.get("task") != "Ref2VA":                     # Ref2VA clips: engine_cmd decides (their blocks must stay loaded)
        more += ref_attention(plan)
    return more


# Every other clip keeps its route (Turbo v4, or the Ref2V Turbo: 4 NFE preview, 8 NFE quality) and runs it with the fast
# path's engine switches: the bit-identical ones (DRIVE_SAME_OUTPUT) always, and with plan["int8"] also the parts that are
# not bit-identical: for text and keyframe clips the W8A8 store (reference clips have their own, H3MAC_REF_W8A8), and up to
# the 480P area the int8 video VAE decode with tighter tiles. H3MAC_FAST_PATH=0 turns all of it off (fast_parts_on). Clips
# with a reference video, extensions from the last frames and everything above that area take the int8 decode with the exact
# decode's tiles (INT8_DECODE). A lip-sync clip always takes the fast path's decode, also next to a reference video.
INT8_MAX_PIXELS = 864 * 480


def small_canvas(plan):
    return plan["width"] * plan["height"] <= INT8_MAX_PIXELS


# Their 6 GB buffer cache (--dit-cache-mb) only for a clip of at most this many rows: 5 s at 480P with one reference
# picture (15,795 rows, the largest it was measured with; M5 Ultra: peak 7.92 -> 10.79 GB with all the switches), plus a
# 5 s voice (400 rows). Larger clips run without it, also 480x480 for 10 s (16,200 rows); a Ref2VA clip whose blocks stay
# loaded (keeps_ref_blocks) takes it up to REF_ONE_CALL_MAX_ROWS: 5 s with a 5 s reference video, 34,274 packed rows, peak
# 34.0 -> 35.8 GB, 47 -> 38 s per step.
DIT_CACHE_MAX_ROWS = 16195
# One static gain on the clip's own sound to -16 LUFS, true peak at most -1 dBTP: on the fast path from the start. The
# other routes that make their own sound can be far quieter (a quality text clip came out at -54.9 LUFS, a 720P preview at
# -52.0), and the full gain would raise their noise floor above 5 kHz to -45 and -39 dBFS. They get it with a limit of
# 20 dB, which keeps that floor under -45 dBFS (-46.0 to -57.6 on three quiet clips), and only from an engine that has the
# limit (own_sound_loudness). Not for a locked recording, an extension (it must match the clip it continues) or a voice line.
LOUDNESS = ["--audio-loudness-lufs", "-16"]
LOUDNESS_MAX_GAIN = ["--audio-loudness-max-gain-db", "20"]
LOUDNESS_WARN_GAIN_DB = 35.0
KEYFRAME_TE = "4bit"
KEYFRAME_FIXED_S = 25.0
# references: vision tower, float32 VAE encode of each picture, audio VAE, and the BF16 DiT's larger blocks
REF_FIXED_S = 60.0
MAX_PIXELS = 768 * 1344  # H3's canvas limit (the engine refuses more)
G_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic"}
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}

# ---------------------------------------------------------------- reference mode (Ref2VA) and extend
# The Ref2VA DiT (MiniMax's own BF16 release, streamed block by block like the INT8 one) and its 4-step Turbo LoRAs,
# converted to the engine's layout. Optional: without the DiT and v0.1 `ref` jobs are skipped and text / frames jobs still run.
#   REF_TURBO_VIDEO, lightx2v's v1.0 768p: every Ref2VA clip (ref, extend, drive_audio), see ref_turbo_video().
#   REF_TURBO, Comfy-Org's v0.1: voice lines (tts), whose sound was checked with it, and clips with H3MAC_REF_TURBO=v0.1.
# With v0.1 the camera slides although the prompt asks for a locked one, and the subject leaves the picture. 9 pairs of clips
# with the same picture, prompt and seed (M5 Ultra, 480P, 4-5 s, 2026-12-22): largest shift 150-863 px with v0.1, 0.4-19 px
# with v1.0; no face in 0-23 of 26-31 checked frames against 0 in every clip. Same speed and memory.
REF_TRANSFORMER = MODELS / "MiniMax-H3" / "Ref2VA" / "transformer"
REF_TURBO = MODELS / "MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX"
REF_TURBO_SOURCE = {"repo": "Comfy-Org/MiniMax-H3", "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
                    "file": "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                    "sha256": "5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c"}
REF_TURBO_VIDEO = MODELS / "MiniMax-H3-Ref2V-Turbo-4step-v1.0-768p-MLX"
REF_TURBO_VIDEO_SOURCE = {"repo": "lightx2v/Minimax-h3-Turbo", "revision": "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
                          "file": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                          "sha256": "b4da466e43588004097dfbcde245ccc439c34a26bc997cb76a0b53a1d549ea0d"}
REF_ASSETS = [
    ("MiniMax-H3", H3, "12253298adb81e36757eabebb81d2ba1c0cc70cc",
     ["Ref2VA/model_index.json", "Ref2VA/transformer/*"],
     ["Ref2VA/model_index.json", "Ref2VA/transformer/config.json", "Ref2VA/transformer/model.safetensors.index.json"]),
]
REF_TURBO_LABEL = "Ref2V Turbo 4-step v0.1 (Comfy-Org, MLX)"
REF_TURBO_VIDEO_LABEL = "Ref2V Turbo 4-step v1.0 768p (lightx2v, MLX)"
REF_WEIGHTS = f"MiniMax-H3 Ref2VA (MiniMax, BF16 streamed) + 4-bit text encoder + {REF_TURBO_LABEL}"
REF_IMAGE_SIZE = "match"  # ComfyUI's default: a reference picture is scaled down to the canvas area
# ComfyUI puts a reference video on the 768-pixel canvas of its own aspect ratio (a phone clip: 768x1344, about 54k
# packed rows next to a 480P 5 s clip, several times the time). Here it is scaled down to the clip's area instead,
# like a picture: about twice the rows of the clip alone.
REF_VIDEO_SIZE = "match"
# A reference video's float32 VAE encode (encoder-only, 256-pixel tiles), M6: 55.2 s for the 22 frames of an extension at
# 480x864; the 124 frames of a 5 s video took 327 s when the engine still encoded 136 of them. With ENCODE_MATMUL 10.5 and 53 s.
REF_VIDEO_ENCODE_S = 55.2 / (22 * 480 * 864)  # seconds per pixel-frame
REF_VIDEO_MATMUL_S = 10.5 / (22 * 480 * 864)
# Measured with one picture and a 5 s 480x864 reference video next to a 480x864 5 s clip: 34,454 packed rows,
# 316 s per DiT step, 29 min, 13.3 GB peak. Step time grows with rows^1.45 and memory ~0.35 GB per 1k rows, so a
# reference-video job above this many rows (two such videos would be ~52k: ~50 min, ~19 GB, the MLX limit) is
# skipped with the numbers.
REF_VIDEO_MAX_ROWS = 40000
# The limit of a Mac with 128 GB or more (h3mac_audio.big_mac). Measured on an M5 Ultra 256 GB with the blocks loaded and the
# largest extension there is, 704x1280 and 15 s, 104,401 packed rows: peak 44.7 GB, 285 s per step; 5 s, 42,009 rows:
# 34.2 GB, 54.5 s per step.
REF_VIDEO_MAX_ROWS_BIG = 100000
# extend (H3 Motion Context, as the Colab / local modes): the source's last 3 s at the new clip's size; its last
# 22 frames and 1 s of sound are pinned at the head of the new clip and cut off again; the result is joined on
EXTEND_TAIL_S = float(G.EXTEND["tail_seconds"])
EXTEND_FRAMES = int(G.EXTEND["context_length"])
EXTEND_AUDIO_FRAMES = int(G.EXTEND["audio_context_length"])

# ---------------------------------------------------------------- tts and drive_audio
# tts: the Colab graph (h3_tts32_api.json) on the MLX engine: H3 on a 32x32 canvas with the reference-mode weights
# (Ref2VA DiT + Ref2V turbo), up to 3 voices as <Audio 1..3> (--ref-audio alone), only the sound decoded
# (--audio-only). The prompt, the Traditional -> Simplified dialogue and the seconds come from h3graph (tts_prompt,
# tts_seconds); the cut after the sacrificial lead-in is h3graph.lead_cut with this stack's own timing: its 「嗯」 is
# 0.12-0.3 s, may start 0.13 s in, and the line resumes 1.2-2.45 s in. Measured over 38 clips (M6, 4 lines and 2
# voice prompts, seeds 1-4, BF16 / 4-bit / FL2VA weights): Colab's thresholds (0.2 s lead from 0.15 s, resume by 2.0 s)
# find 10, these 38; every cut lands in the pause (whisper reads the full line after it, without the 嗯). The 嗯 lasts
# 0.14-0.35 s; lines made without a lead (lead_in false, 3 clips) start with a 0.64-0.77 s phrase, so a first sound
# over 0.5 s is taken as an eaten lead: no cut (without max_lead those would have lost their first phrase).
TTS_SIZE = (32, 32)
TTS_STEPS = 5                      # 4 NFE: what the Ref2V turbo LoRA is made for
TTS_LEAD_CUT = {"min_lead": 0.12, "max_resume": 2.6, "min_start": 0.10, "max_lead": 0.5, "max_click": 0.03,
                "short_lead": (0.06, 0.5)}
# Voice lines run a 4-bit build of the Ref2VA DiT, made here by setup from the BF16 one (the engine's
# scripts/build_stream_quant.py: attention / FFN at 4 bits, group 64, AdaLN at 8; every file checked against
# mac/ref2va-4bit.sha256): 32x32 forwards are short, so reading the BF16 weights (35 GB per forward) was the whole
# cost. Measured on the M6 24 GB, 5 s line, warm: BF16 49 s, 4-bit 20 s, 4-bit with its blocks kept between the four
# forwards (--dit-resident-gb, 12 GB, no swap) 18 s; same CER (0) and DNSMOS SIG (3.4 vs 3.5), speaker similarity
# 0.91 to the BF16 line of the same seed. Only voice lines use it; without it they run the BF16 DiT.
TTS_Q4 = MODELS / "MiniMax-H3-Ref2VA-MLX-4bit"
TTS_Q4_GB = 25
TTS_Q4_MANIFEST = MAC / "ref2va-4bit.sha256"
TTS_Q4_RESIDENT_GB = 12
# A set's DiT has no 4-bit build: on a 24 GB Mac its voice lines run on its W8A8 store with 8 GB of blocks kept. Timed with the
# official store there (h3mac_audio): 21.1 s, 24.8 without kept blocks, 15.2 for the 4-bit DiT.
TTS_SET_RESIDENT_GB = 8
TTS_SET_EST_S = 21.1
# drive_audio: engine switches whose output is bit-identical (fused LoRA/AdaLN kernels, buffer recycling, faster text
# encoder stream, a decoder-only video VAE); the two caches are added with their paths
DRIVE_SAME_OUTPUT = ["--text-encoder-fast-stream", "--sdpa-out-concat", "--lora-fused-swiglu", "--lora-fused-residual",
                     "--adaln-affine-metal", "--dit-cache-mb", "6144", "--video-vae-cache-mb", "256",
                     "--video-vae-decoder-only"]
# ... and the fast path's video VAE decode: int8 fused decoder projections, fused Q/K norm, rotary cache, tighter tiles
# (not bit-identical: PSNR 44.5 dB / SSIM 0.988 against the exact decode, same lip sync by SyncNet)
DRIVE_FAST_VAE = ["--video-vae-fast-qk-norm", "--video-vae-rope-cache", "--video-vae-decode-overlap", "32",
                  "--video-vae-tight-tiles", "--video-vae-w8a8", "fused"]
# The same int8 decoder with the exact decode's own tiles, for the clips that kept the exact decode until 2026-12-24: 53 to
# 55 dB against it, the tighter tiles 38 to 41; against the source at most 0.01 dB below the exact decode, they 0.2 to 0.65.
# M6: 39 frames at 480x864 23.2 -> 11.6 s (tight 5.6); at 1280x704 45 -> 24.5 s, 55 to 56 dB.
INT8_DECODE = ["--video-vae-fast-qk-norm", "--video-vae-rope-cache", "--video-vae-w8a8", "fused"]
# drive_audio on a Mac with the memory for it: all 50 BF16 blocks (38.5 GB) stay loaded after the first forward instead of
# being read again for every step (same output, md5 equal). M5 Ultra 256 GB, 480x864: 150 -> 80 s, 63 s with the fast
# VAE decode, peak 48 GB; the largest case at that size (15 s with a picture, 45,268 rows) 330 s, peak 57.1 GB, no swap.
# Only measured up to 480P: larger canvases stay streamed, except with the W8A8 store (h3mac_audio.REF_W8A8_RESIDENT)
DRIVE_RESIDENT = {"min_total_gb": 128, "resident_gb": 40, "memory_limit_gb": 64, "max_pixels": 480 * 864}
TTS_SPARE_WARN = 1.25  # an explicit tts seconds above 1.25x the text's own need gets a warning (spare time -> garble)
TTS_EST_S = {True: 15.5, False: 40.0}  # 4-bit / BF16, M6 24 GB, 5 s line, warm (measured 15.45 / 39.6 s)
OPENCC = "opencc"                  # imported by the engine's own Python (engine dependency opencc-python-reimplemented)
# drive_audio: the recording is locked into the clip's audio (--drive-audio: clean, never denoised) and also given as
# the first audio reference, so the prompt's <Audio 1> / @音訊1 is the recording (as the Colab route does). The mp4's
# sound is the recording itself. Reference-mode weights; frames mode, extend and other audio inputs are refused by
# h3graph.plan_video, exactly as on Colab.

OTHER_ROUTE = "在這台 Mac 上請改用 Colab 版或有 NVIDIA 顯示卡的電腦做這種工作。"
SKIP = {
    "ref": "這台 Mac 還沒有參考生成的權重（Ref2VA DiT 與它的 Turbo LoRA，約 70 GB）：跑 `sh h3mac.sh setup` 會下載。"
           "這一段沒有生成（純文字與頭尾格不受影響）。",
    "image": "這台 Mac 還沒有生圖的權重（P-Image-OSS：文字編碼器、圖片 VAE、LoRA，約 17 GB）："
             "跑 `sh h3mac.sh setup` 會下載。這一段沒有生成。",
    "image_engine": "裝好的 Mac 引擎還沒有生圖（scripts/generate_image.py）：更新 skill 後跑 `sh h3mac.sh setup` "
                    "換成含生圖的引擎版本。這一段沒有生成。" + OTHER_ROUTE,
    "tts": "這台 Mac 還沒有配音要用的權重（和參考生成同一組：Ref2VA DiT 與它的 Turbo LoRA，約 70 GB）："
           "跑 `sh h3mac.sh setup` 會下載。這一段沒有生成。",
    "drive_audio": "這台 Mac 還沒有鎖音要用的權重（和參考生成同一組：Ref2VA DiT 與它的 Turbo LoRA，約 70 GB）："
                   "跑 `sh h3mac.sh setup` 會下載。這一段沒有生成。",
}


# ---------------------------------------------------------------- small helpers
def say(msg):
    print(msg, flush=True)


def uv_exe():
    for c in (shutil.which("uv"), Path.home() / ".local" / "bin" / "uv"):
        if c and Path(c).is_file():
            return str(c)
    return None


def ffmpeg_exe():
    """Our pinned ffmpeg, else one on PATH (check() verifies it has libx264 and aac)."""
    if FFMPEG.exists():
        return str(FFMPEG)
    return shutil.which("ffmpeg")


def read_manifest(path):
    """`<sha256>  <relative path>` lines (shasum -a 256 format) -> {path: sha256}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            out[rel] = digest
    return out


def tree_mismatches(root, manifest):
    """Files under `root` that are missing or whose sha256 differs from the manifest."""
    bad = []
    for rel, digest in manifest.items():
        f = Path(root) / rel
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad


def installed_version(root):
    f = Path(root) / "VERSION"
    return f.read_text(encoding="utf-8").strip() if f.is_file() else None


def free_memory_gb():
    """Memory the OS could hand out now (free + inactive + speculative + purgeable), from vm_stat."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = int(re.search(r"page size of (\d+)", out).group(1)) if "page size of" in out else 16384
    pages = {k.strip(): int(v.strip().rstrip(".")) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.?$", out, re.M)}
    n = sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))
    return n * page / 2**30


def total_memory_gb():
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    except (OSError, ValueError):
        return None


def swap_used_gb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) / 1024 if m else None


# ---------------------------------------------------------------- planning (no GPU needed; unit-tested)
def canvas(job, profile, auto_size=None):
    """(width, height) the way the Colab/local modes size a video (h3graph.dims), default resolution per profile.
    auto_size: what aspect "auto" follows, 16:9 without it."""
    res = job.get("resolution") or PROFILES[profile]["resolution"]
    return G.dims(job.get("aspect", "auto"), res, auto_size)


def frames_for(seconds):
    """The engine snaps the frame count up to 17n+5 at 24 fps (packing.align_num_frames)."""
    n = max(1, int(round(float(seconds) * 24)))
    while n % 17 != 5:
        n += 1
    return n


def tokens_for(width, height, seconds):
    latent_frames = (frames_for(seconds) - 5) // 17 * 5 + 2
    return latent_frames * (height // 32) * (width // 32)  # VAE /16, patch 2x2


def estimate_seconds(width, height, seconds, steps, m=MEASURED, rows=0):
    scale = ((tokens_for(width, height, seconds) + rows) / MEASURED["tokens"]) ** m["power"]
    fixed = m["fixed_s"] * width * height * frames_for(seconds) / MEASURED["pixel_frames"]
    return fixed + (steps - 1) * m["s_per_nfe"] * scale


def faster_estimate_s(width, height, seconds, steps, pictures=0, ref=False, rows=None, frames=0, exact=False, drive=False,
                      start=None):
    """Seconds of a job with the fast path's switches; None when it runs without them (H3MAC_FAST_PATH=0) or, for reference
    clips (ref), without the W8A8 store. rows: what the references add, else counted from the number of pictures (a keyframe:
    its DiT rows and as many vision tokens, like a reference picture of the canvas's shape). frames: of reference videos and of
    the end of an extended clip, to encode. exact: the clip keeps the exact decode's tiles. drive: a lip-sync clip. Those two
    never use the FL2VA DiT's W8A8 store, so they do not need it. start: what small_start gave."""
    import h3mac_audio as A
    small = width * height <= INT8_MAX_PIXELS
    if not fast_parts_on() or small and not (exact or drive) and not int8_ready() or ref and not A.ref_w8a8_on(sys.modules[__name__]):
        return None
    m = dict(MEASURED_FASTER[small])
    m["s_per_nfe"] *= REF_NFE_FACTOR if ref else 1
    if not small and not ref and int8_ready():
        m = dict(MEASURED_LARGE_INT8)
    elif exact or not small:
        m["fixed_s"] = MEASURED_FASTER[False]["fixed_s"] - INT8_DECODE_SAVES_S
    encode = REF_VIDEO_MATMUL_S if engine_knows(ENCODE_MATMUL) else REF_VIDEO_ENCODE_S
    first = 0
    if start:
        *small_canvas, forwards = start
        steps -= forwards
        # a keyframe has its DiT rows on the small canvas and its vision tokens from the full one
        beside = pictures * sum(ref_picture_rows(*c, *c) for c in (small_canvas, (width, height))) // 2
        stock = 1 if small or int8_ready() else MEASURED_FASTER[False]["s_per_nfe"] / MEASURED_FASTER[True]["s_per_nfe"]
        first = forwards * stock * forward_s(tokens_for(*small_canvas, seconds) + 77 + 2 * round(seconds * 40) + beside)
    rows = pictures * ref_picture_rows(width, height, width, height) if rows is None else rows
    return (RUNNER_S + pictures * PICTURE_FIXED_S + frames * width * height * encode + first
            + estimate_seconds(width, height, seconds, steps, m, rows))


def sound_first_s(seconds, pictures=0, width=0, height=0):
    """Seconds of the forwards that make a clip's sound before its picture. They see its first and last picture as vision tokens."""
    seen = pictures * ref_picture_rows(width, height, width, height) // 2 if pictures else 0
    return SOUND_STEPS * forward_s(tokens_for(*SOUND_CANVAS, seconds) + 77 + 2 * round(seconds * 40) + seen)


def clip_estimate_s(width, height, seconds, steps, pictures, prompt="", last=False):
    """Seconds of a clip from text, or from its first and last picture (last: it has a last one), that is not on the fast path."""
    start = small_start(width, height, steps, pictures)
    sound = 0
    if picture_turbo(steps, pictures, seconds, prompt, last):
        steps, sound = PICTURE_STEPS, sound_first_s(seconds, pictures, width, height) if picture_prompt(prompt, seconds) else 0
    est = faster_estimate_s(width, height, seconds, steps, pictures, start=start)
    if est:
        return est + sound
    first = 0
    if start:
        *small_canvas, forwards = start
        steps -= forwards
        first = estimate_seconds(*small_canvas, seconds, forwards + 1) - estimate_seconds(*small_canvas, seconds, 1)
    return first + sound + estimate_seconds(width, height, seconds, steps) + (KEYFRAME_FIXED_S if pictures else 0)


def image_size(path):
    """(width, height) of a picture as ffmpeg's header reports it (no Pillow in this Python)."""
    ff = ffmpeg_exe()
    if not ff:
        return None
    head = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    m = re.search(r"Video: [^\n]*?(\d{2,5})x(\d{2,5})", head)
    return (int(m.group(1)), int(m.group(2))) if m else None


def write_picture(args, dst):
    """ffmpeg ARGS -> the PNG dst, in one step: `run` plans before it takes the lock, so a second run on the same
    manifest may write the picture that the first one, or its engine, is reading."""
    tmp = Path(dst).with_name(f"{Path(dst).stem}.{os.getpid()}.tmp.png")
    try:
        r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", *args, "-pix_fmt", "rgb24", str(tmp)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not tmp.is_file():
            return False
        os.replace(tmp, dst)
        return True
    finally:
        tmp.unlink(missing_ok=True)


def keyframe_file(ref, base):
    """A first/last value: a file next to the manifest, or @id = that earlier job's picture in out/."""
    base = Path(base or ".")
    if str(ref).startswith("@"):
        hits = [p for p in sorted((base / "out").glob(f"{ref[1:]}.*")) if p.suffix.lower() in G_IMAGE_EXT]
        return hits[0] if hits else None
    p = base / ref
    return p if p.is_file() else None


def fit_keyframe(src, dst, width, height, stretch):
    """The keyframe the engine will see, written as a canvas-sized PNG: the first keyframe stretched, a later one
    cover-cropped (packing.prepare_keyframe_image). ffmpeg's decode also applies JPEG EXIF orientation."""
    fit = (f"scale={width}:{height}:flags=lanczos" if stretch else
           f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}")
    return write_picture(["-i", str(src), "-frames:v", "1", "-vf", fit], dst)


def plan_keyframes(job, base, profile, rng, seconds):
    """Frames mode through the skill's own planner (h3graph.plan_video): canvas from the first keyframe when
    aspect is auto, the alignment line H3 expects (at the clip's real length), the seed. The keyframes are decoded
    (EXIF-oriented) and fitted to the canvas here, so the engine, its vision tower and the frame-match check all
    see the same canvas-sized pictures. Returns (plan, [(fitted png, anchor)]) or (skip reason, None)."""
    base = Path(base or ".")
    kdir = base / ".h3mac" / "keyframes"
    kdir.mkdir(parents=True, exist_ok=True)
    items, decoded = {}, {}
    for anchor in ("first", "last"):
        ref = job.get(anchor)
        if not ref:
            continue
        path = keyframe_file(ref, base)
        if path is None:
            return f"{anchor}: {ref} 找不到（@id 要指向 out/ 裡已經有的圖片，或這一批前面的 image 工作）", None
        oriented = kdir / f"{job['id']}_{anchor}_src.png"
        size = image_size(oriented) if write_picture(["-i", str(path), "-frames:v", "1"], oriented) else None
        if not size:
            return f"{anchor}: 讀不到 {path.name}（不是圖片？）", None
        decoded[anchor] = oriented
        items[anchor] = {"kind": "image", "name": path.name, "width": size[0], "height": size[1]}
    try:
        plan = G.plan_video(dict(job, resolution=job.get("resolution") or PROFILES[profile]["resolution"],
                                 seconds=round(seconds, 2)),
                            first=items.get("first"), last=items.get("last"), rng=rng)
    except ValueError as e:
        return str(e), None
    fitted = []
    for index, anchor in enumerate(a for a in ("first", "last") if a in items):
        dst = kdir / f"{job['id']}_{anchor}.png"
        if not fit_keyframe(decoded[anchor], dst, plan["width"], plan["height"], stretch=index == 0):
            return f"{anchor}: ffmpeg 無法把 {items[anchor]['name']} 調成 {plan['width']}×{plan['height']}", None
        fitted.append((dst, anchor))
    return plan, fitted


def media_kind(path):
    ext = Path(path).suffix.lower()
    return ("image" if ext in G_IMAGE_EXT else "audio" if ext in AUDIO_EXT else "video" if ext in VIDEO_EXT
            else None)


def probe(path):
    """What ffmpeg's header says about a media file: (width, height) of its picture as it is shown, seconds, has
    audio. A phone stores a portrait clip landscape with a display rotation; ffmpeg applies it when decoding, so the
    size is swapped here to match."""
    head = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    v = re.search(r"Video: [^\n]*?(\d{2,5})x(\d{2,5})", head)
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", head)
    secs = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else None
    size = (int(v.group(1)), int(v.group(2))) if v else None
    r = re.search(r"(?:display ?matrix: rotation of|rotate\s*:)\s*(-?[\d.]+)", head, re.IGNORECASE)
    if size and r and round(float(r.group(1))) % 180 == 90:
        size = (size[1], size[0])
    return size, secs, "Audio:" in head


# During `run`: ids of this batch that have not finished yet, and those that finished without a file (error/skipped).
# A reference to either waits (deferred) instead of reading a file an earlier run left in out/.
# pixels: clips to continue from frames, not the latent; sizes: what the batch's pictures will measure (id: (width, height))
RUN_STATE = {"pending": set(), "failed": set(), "pixels": set(), "sizes": {}}


def note_picture_size(job, plan):
    """Keep what a picture of the batch will measure, for the clips that start from it. An edit that follows a picture which
    is not made yet has no size of its own to keep."""
    if "skip" not in plan and not (plan.get("deferred") and job.get("aspect", "auto") == "auto"):
        RUN_STATE["sizes"][job["id"]] = plan["width"], plan["height"]


def start_picture_size(ref, base, batch_ids):
    """(width, height) of a first/last picture for a clip that still waits for one: of the file (decoded, because the header
    of a photo taken upright gives the size before it is turned), or what the batch will make."""
    if not (ref.startswith("@") and ref[1:] in batch_ids and batch_unready(ref[1:])):
        path = keyframe_file(ref, base)
        if path is not None:
            said = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path), "-frames:v", "1", "-f", "null", "-"],
                                  capture_output=True, text=True).stderr
            size = re.search(r"Video: [^\n]*?(\d{2,5})x(\d{2,5})", said[max(0, said.find("Output #0")):])
            return (int(size.group(1)), int(size.group(2))) if size else None
    return RUN_STATE["sizes"].get(ref[1:])


def batch_unready(key):
    return key in RUN_STATE["pending"] or key in RUN_STATE["failed"]


def batch_file(ref, base, batch_ids=()):
    """A manifest file field: a path next to the manifest, or @id / an earlier job's id (extend) = its file in out/.
    Returns (path or None, produced_in_this_batch): an id of this batch that has not finished in this run gives
    (None, True) (deferred); an @id that is neither in the batch nor in out/ gives (None, False) (not found)."""
    base = Path(base or ".")
    ref = str(ref)
    key = ref[1:] if ref.startswith("@") else ref
    if ref.startswith("@") or key in batch_ids:
        if key in batch_ids and batch_unready(key):
            return None, True
        hits = sorted(p for p in (base / "out").glob(f"{key}.*") if media_kind(p))
        return (hits[0] if hits else None), key in batch_ids
    p = base / ref
    return (p if p.is_file() else None), False


def ref_item(path, work, tag):
    """A media item for h3graph.plan_video. Pictures are decoded once to an EXIF-oriented PNG (the engine and the
    canvas both see the upright picture); audio and video are read where they are."""
    kind = media_kind(path)
    if kind is None:
        raise ValueError(f"不支援的檔案格式：{Path(path).name}")
    item = {"kind": kind, "name": Path(path).name, "path": str(path), "width": None, "height": None,
            "has_audio": False}
    if kind == "image":
        oriented = Path(work) / f"{tag}.png"
        size = image_size(oriented) if write_picture(["-i", str(path), "-frames:v", "1"], oriented) else None
        if not size:
            raise ValueError(f"讀不到 {Path(path).name}（不是圖片？）")
        item.update(path=str(oriented), width=size[0], height=size[1])
    else:
        size, secs, has_audio = probe(path)
        item.update(seconds=secs, has_audio=has_audio)
        if size:
            item["width"], item["height"] = size
    return item


def ref_picture_rows(w, h, width, height):
    """Packed rows a reference picture adds at REF_IMAGE_SIZE "match": its DiT rows and as many vision tokens."""
    scale = min(1.0, (width * height / (w * h)) ** 0.5)
    rw, rh = max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)
    return 2 * (rw // 32) * (rh // 32)


def ref_video_frames(video_seconds, seconds):
    """Frames of a reference video the engine keeps: cut to the clip's length, down to 17n+5 (0 when too short)."""
    frames = min(frames_for(seconds), int(video_seconds * 24))
    frames -= (frames - 5) % 17 if frames >= 5 else frames
    return frames if frames >= 5 else 0


def ref_video_rows(w, h, video_seconds, has_audio, width, height, seconds):
    """Packed rows a reference video adds at REF_VIDEO_SIZE "match": its latent frames at about the clip's area,
    the vision tokens of its 2 fps frames (two frames a block) and its sound, all cut to the clip's length."""
    frames = ref_video_frames(video_seconds, seconds)
    if not frames:
        return 0
    per_frame = ref_picture_rows(w, h, width, height) // 2  # DiT rows of one latent frame = vision tokens of a block
    latent_frames = (frames - 5) // 17 * 5 + 2
    blocks = -(-len(range(0, frames, 12)) // 2)
    return latent_frames * per_frame + blocks * per_frame + (2 * round(frames / 24 * 40) if has_audio else 0)


def extend_rows(width, height):
    """Packed rows of the end of another clip that an extension starts from: 7 latent frames and one second of sound."""
    return 7 * (height // 32) * (width // 32) + 80


def video_items(items):
    """The reference videos among ref_item's media items, as the planners keep them."""
    return [(i["path"], i["width"], i["height"], i["seconds"], i.get("has_audio", False)) for i in items
            if i["kind"] == "video" and i["width"] and i.get("seconds")]


def waiting_rows(job, videos, width, height, seconds):
    """(pictures, packed rows of the references) of a Ref2VA clip that waits for a file of its batch, from what is known: the
    reference videos on disk (video_items), and every other input that is not a sound as a picture of the clip's size, also an
    @id not made yet."""
    extend = bool(job.get("extend"))
    pictures = extend + sum(1 for i in job.get("inputs") or [] if media_kind(str(i)) not in ("audio", "video"))
    return pictures, (pictures * ref_picture_rows(width, height, width, height) + extend * extend_rows(width, height)
                      + sum(ref_video_rows(w, h, secs, sound, width, height, seconds) for _, w, h, secs, sound in videos))


def waiting_estimate(job, videos, width, height, seconds, steps):
    """faster_estimate_s of a Ref2VA clip that waits for a file of its batch (waiting_rows)."""
    extend = bool(job.get("extend"))
    pictures, rows = waiting_rows(job, videos, width, height, seconds)
    encoded = extend * EXTEND_FRAMES + sum(ref_video_frames(v[3], seconds) for v in videos)
    drive = bool(job.get("drive_audio"))
    return faster_estimate_s(width, height, seconds, steps, pictures, True, rows, encoded, encoded > 0 and not drive, drive)


def plan_ref(job, base, profile, rng, batch_ids=()):
    """Reference mode through the skill's own planner (h3graph.plan_video): @圖片N / @音訊N -> <Picture N> /
    <Audio N> in mention order, the canvas (16:9 unless aspect says otherwise; an extension follows its source), the
    seed. extend adds the source's last frame as the last <Picture k> and pins its tail. Returns (plan, None) or
    (None, skip reason); a plan whose files come from an earlier job of this batch that has not run yet is marked
    deferred (planned again right before it runs)."""
    base = Path(base or ".")
    work = base / ".h3mac" / "refs"
    work.mkdir(parents=True, exist_ok=True)
    items, deferred = [], False
    for n, ref in enumerate(job.get("inputs") or []):
        path, produced = batch_file(ref, base, batch_ids)
        if path is None:
            if produced:
                deferred = True
                continue
            return None, f"inputs：{ref} 找不到"
        try:
            items.append(ref_item(path, work, f"{job['id']}_in{n}"))
        except ValueError as e:
            return None, str(e)
    src = None
    if job.get("extend_from") not in (None, *EXTEND_FROM):
        return None, f"extend_from 只能寫 {' 或 '.join(EXTEND_FROM)}"
    if job.get("extend"):
        path, produced = batch_file(job["extend"], base, batch_ids)
        if path is None:
            if not produced:
                return None, f"extend：{job['extend']} 找不到"
            deferred = True
        elif media_kind(path) != "video":
            return None, "extend 只能接影片"
        else:
            size, secs, has_audio = probe(path)
            if not size or not secs:
                return None, f"extend：讀不到 {path.name}"
            last = work / f"{job['id']}_last.png"
            if not write_picture(["-sseof", "-1.5", "-i", str(path), "-update", "1"], last):
                return None, f"extend：讀不到 {path.name} 的最後一格"
            src = {"path": str(path), "width": size[0], "height": size[1], "has_audio": has_audio, "seconds": secs,
                   "last_frame": {"kind": "image", "name": last.name, "path": str(last), "width": size[0],
                                  "height": size[1], "has_audio": False}}
    if deferred:
        width, height = canvas(job, profile)
        return {"deferred": True, "width": width, "height": height, "videos": video_items(items)}, None
    if src is None and not items:
        return None, "ref 模式沒有任何素材（inputs 是空的）"
    job = dict(job, resolution=job.get("resolution") or PROFILES[profile]["resolution"])
    last_label = None
    if src and not G.MENTION_RE.search(job["prompt"]):
        # A prompt already written with H3's own labels (a rewriter's output) names the source's last frame as the
        # picture after the inputs' pictures. plan_video appends that frame itself and states what it is, so the
        # label is held out of the @-mention mapping and put back with the frame's final number.
        k = sum(1 for i in items if i["kind"] == "image") + 1
        text = re.sub(rf"\n?<Picture {k}> is the last frame of the previous clip[^\n]*", "", job["prompt"])
        last_label = "\x00LAST\x00"
        job["prompt"] = text.replace(f"<Picture {k}>", last_label)
    try:
        g = G.plan_video(job, inputs=items, extend=src, rng=rng)
    except ValueError as e:
        if "音訊" in str(e) or "Audio" in str(e) or "audio" in str(e):
            if any(i["kind"] == "video" and i.get("has_audio") for i in items):
                return None, (f"{e}。@音訊N（<Audio N>）是 inputs 裡第 N 個聲音檔；參考影片自己的聲音不用點名，"
                              "它會自動當成參考（H3 把它排在聲音檔前面，編號由這裡處理）")
        return None, str(e)
    chosen = g["chosen"]
    if last_label:
        g["final_prompt"] = g["final_prompt"].replace(last_label, f"<Picture {len(chosen['image'])}>")
    if not chosen["image"] and not chosen["video"]:
        return None, ("沒有用 @圖片N／@影片N 點名任何圖片或影片：參考生成至少要一張圖或一支影片（聲音不能單獨當參考）。"
                      "純文字影片請寫 mode: text")
    for v in chosen["video"]:
        if not v.get("width") or not v.get("seconds"):
            return None, f"讀不到參考影片 {v['name']} 的畫面"
        if v["seconds"] < 0.25:
            return None, f"參考影片 {v['name']} 太短：至少要 5 格（約 0.2 秒）"
    sound = sum(1 for v in chosen["video"] if v.get("has_audio"))
    if sound and chosen["audio"]:
        # H3 numbers a reference video's sound as an <Audio j> of its own, before the audio clips (ComfyUI's order:
        # pictures, videos with their sound, audio clips): the clips' labels move up by that many.
        g["final_prompt"] = re.sub(r"<Audio (\d+)>", lambda m: f"<Audio {int(m.group(1)) + sound}>", g["final_prompt"])
    if src and EXTEND_FRAMES / 24 >= frames_for(float(job.get("seconds", 10))) / 24 - 0.5:
        return None, f"extend 的新片段太短：開頭 {EXTEND_FRAMES} 格會被切掉，seconds 至少要 2"
    g["images"] = [i["path"] for i in chosen["image"]]
    g["audios"] = [i["path"] for i in chosen["audio"]]
    g["videos"] = [(i["path"], i["width"], i["height"], i["seconds"], i.get("has_audio", False))
                   for i in chosen["video"]]
    g["extend_src"] = src
    return g, None


def tw2s_batch(texts):
    """OpenCC Traditional(Taiwan) -> Simplified for several lines in one engine-Python call, or None (no OpenCC)."""
    if not texts:
        return []
    code = ("import json, sys, opencc; c = opencc.OpenCC('tw2s'); "
            "print(json.dumps([c.convert(t) for t in json.load(sys.stdin)], ensure_ascii=False))")
    try:
        r = subprocess.run([str(PY), "-I", "-c", code], input=json.dumps(texts, ensure_ascii=False),
                           capture_output=True, text=True, timeout=60)
        out = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        out = None
    return out if isinstance(out, list) and len(out) == len(texts) else None


def pronounce(text, table):
    """``text`` (spoken dialogue) with a job's "pronounce" ({"written": "spoken"}) applied, longest first: names, brands and
    rare characters that the model reads wrong, written as common ones with the same sound."""
    for k in sorted(filter(None, table), key=len, reverse=True):
        text = text.replace(k, table[k])
    return text


def tts_prompt(text, lead, spoken=None):
    """h3graph.tts_prompt with the dialogue converted in one batch, then the job's own pronunciations (spoken words only).
    Returns (prompt, chars, converted?)."""
    spoken = spoken or {}
    seen = []
    G.tts_prompt(text, lead=lead, convert=lambda t: seen.append(t) or t)   # which lines would be converted
    done = tw2s_batch(seen)
    if seen and done is None:
        prompt, chars = G.tts_prompt(text, lead=lead, convert=lambda t: pronounce(t, spoken))
        return prompt, chars, False
    table = dict(zip(seen, done or []))
    prompt, chars = G.tts_prompt(text, lead=lead, convert=lambda t: pronounce(table.get(t, t), spoken))
    return prompt, chars, bool(seen)


def tts_q4_ready():
    """The 4-bit voice-line DiT is complete (every file its manifest names; hashes are checked by setup). It is made from
    the official DiT, so a set with its own does not use it."""
    return not set_dir("transformer") and TTS_Q4_MANIFEST.is_file() and all((TTS_Q4 / rel).is_file() for rel in read_manifest(TTS_Q4_MANIFEST))


def plan_tts(job, base, profile, rng=None, batch_ids=()):
    """A voice line on the 32x32 canvas: sound only, up to 3 voice references (files, or @id of an earlier tts /
    video job's output)."""
    if not ref_ready():
        return {"skip": SKIP["tts"]}
    base = Path(base or ".")
    voices, deferred = [], False
    for ref in (job.get("voices") or [])[:3]:
        path, produced = batch_file(ref, base, batch_ids)
        if path is None:
            if produced:
                deferred = True
                continue
            return {"skip": f"voices：{ref} 找不到"}
        kind = media_kind(path)
        if kind not in ("audio", "video") or (kind == "video" and not probe(path)[2]):
            return {"skip": f"voices 只能放聲音檔（或有聲音的影片）：{path.name}"}
        voices.append(str(path))
    lead = job.get("lead_in", True)
    spoken = job.get("pronounce")
    if spoken is not None and not (isinstance(spoken, dict) and all(isinstance(v, str) for v in spoken.values())):
        return {"skip": "pronounce 要是 {\"寫法\": \"讀法\"} 的對照表（都是文字）"}
    prompt, chars, converted = tts_prompt(job["prompt"], lead, spoken)
    seconds = G.tts_seconds(chars, job.get("seconds"), lead)
    width, height = TTS_SIZE
    plan = {"kind": "tts", "width": width, "height": height, "seconds": seconds, "frames": frames_for(seconds),
            "seed": G.pick_seed(job.get("seed"), rng), "steps": TTS_STEPS, "profile": dict(PROFILES[profile]),
            "prompt": prompt, "warnings": [], "mode": "tts", "task": "Ref2VA" if (voices or deferred) else "T2VA",
            "voices": voices, "lead_in": bool(lead), "tw2s": converted, "images": [], "q4": tts_q4_ready()}
    plan["estimate_s"] = TTS_SET_EST_S if set_dir("transformer") else TTS_EST_S[plan["q4"]]
    if deferred:
        plan["deferred"] = True
    if chars and not converted and any(m.group(1).strip().lower() in G.CHINESE_TAGS for m in G.D_RE.finditer(job["prompt"])):
        plan["warnings"].append("沒有 OpenCC：台詞照原文送出（繁體比較容易讀錯字）")
    if job.get("model_set") or job.get("intensity", "off") != "off":
        plan["warnings"].append("model_set／intensity 對配音沒有作用")
    need = G.tts_seconds(chars, None, lead)
    if job.get("seconds") and chars and seconds > need * TTS_SPARE_WARN:
        # measured 2026-12-21: a 47-character line needing 11.6 s, given 15 s: invented speech in 5 of 6 clips
        plan["warnings"].append(f"seconds {seconds:g} 比台詞需要的 {need:g} 秒多很多：模型容易自己補上聽不懂的話，"
                                "建議不要寫 seconds（讓它依台詞長度算）")
    return plan


def plan_drive(job, base, profile, rng=None, batch_ids=()):
    """A video locked to a recording (drive_audio): h3graph.plan_video with drive=, so the refusals, the clip length
    (the recording's, at most 15 s) and <Audio 1> = the recording are the Colab route's. Returns (plan_video's plan,
    the recording's path) or (None, skip reason); a deferred plan when a file comes from an earlier job of this batch."""
    base = Path(base or ".")
    work = base / ".h3mac" / "refs"
    work.mkdir(parents=True, exist_ok=True)
    path, produced = batch_file(job["drive_audio"], base, batch_ids)
    deferred = path is None and produced
    if path is None and not produced:
        return None, f"drive_audio：{job['drive_audio']} 找不到"
    items = []
    for n, ref in enumerate(job.get("inputs") or []):
        p, made = batch_file(ref, base, batch_ids)
        if p is None:
            if made:
                deferred = True
                continue
            return None, f"inputs：{ref} 找不到"
        try:
            items.append(ref_item(p, work, f"{job['id']}_in{n}"))
        except ValueError as e:
            return None, str(e)
    if deferred:
        length = path and media_kind(path) != "image" and probe(path)[1]   # None: the recording itself is not made yet
        return {"deferred": True, "videos": video_items(items), "drive_seconds": length or None}, None
    try:
        drive = ref_item(path, work, f"{job['id']}_drive")
    except ValueError as e:
        return None, str(e)
    job = dict(job, resolution=job.get("resolution") or PROFILES[profile]["resolution"])
    try:
        g = G.plan_video(job, inputs=items if job.get("mode", "ref") == "ref" else (), rng=rng, drive=drive)
    except ValueError as e:
        return None, str(e)
    chosen = g["chosen"]
    sound = sum(1 for v in chosen["video"] if v.get("has_audio"))
    if sound:
        # the engine packs a reference video's own sound as an <Audio j> before the audio clips: the recording's label
        # (every <Audio N> here is the recording, plan_video refuses other audio) moves up by that many
        g["final_prompt"] = re.sub(r"<Audio (\d+)>", lambda m: f"<Audio {int(m.group(1)) + sound}>", g["final_prompt"])
    for v in chosen["video"]:
        if not v.get("width") or not v.get("seconds"):
            return None, f"讀不到參考影片 {v['name']} 的畫面"
    g["images"] = [i["path"] for i in chosen["image"]]
    g["videos"] = [(i["path"], i["width"], i["height"], i["seconds"], i.get("has_audio", False)) for i in chosen["video"]]
    g["drive_path"] = str(path)
    g["drive_seconds"] = drive.get("seconds")
    return g, None


def pictures_only(plan):
    """A clip from reference pictures (with or without voices): no reference video, and no frames pinned for an extension
    (one that continues from a latent adds no rows)."""
    return (bool(plan.get("ref_images")) and not plan.get("ref_videos")
            and (not plan.get("extend_src") or bool(plan.get("hold_tail"))))


def keeps_ref_blocks():
    """Whether Ref2VA clips keep their W8A8 blocks loaded: a Mac with the memory, the store built, the parts on."""
    import h3mac_audio as A
    me = sys.modules[__name__]
    return fast_parts_on() and A.ref_w8a8_on(me) and A.big_mac(me)


def remove_tree(path):
    """A folder, or the file or link that is in its place (a link's target stays)."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path, ignore_errors=True)


def adapter_ready(folder, hashes=False):
    """A converted LoRA is complete: its manifest, an index that names the same shards, and every shard with the right
    size (hashes=True, in setup: and the right sha256)."""
    try:
        out = json.loads((folder / "conversion_manifest.json").read_text(encoding="utf-8"))["output"]
        shards = out["streaming_shards"]
        index = json.loads((folder / out["streaming_index"]).read_text(encoding="utf-8"))["weight_map"]
        return bool(shards) and set(index.values()) == {s["file"] for s in shards} and all(
            (folder / s["file"]).stat().st_size == s["bytes"] for s in shards) and (
            not hashes or all(sha256_file(folder / s["file"]) == s["sha256"] for s in shards))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def ref_turbo_wanted():
    """H3MAC_REF_TURBO without a leading v, in lower case: "0.1", "1.0", "" when unset (anything else counts as unset)."""
    return os.environ.get("H3MAC_REF_TURBO", "").strip().lower().removeprefix("v")


def ref_turbo_video():
    """The Turbo LoRA of a Ref2VA clip: v1.0 768p, or v0.1 with H3MAC_REF_TURBO=v0.1 and until setup has converted v1.0
    (`check` says so, and results.json names the one that ran)."""
    return REF_TURBO_VIDEO if ref_turbo_wanted() != "0.1" and adapter_ready(REF_TURBO_VIDEO) else REF_TURBO


def ref_dit_ready():
    """The Ref2VA DiT: its config and every shard its index names. A set with its own DiT was checked as a whole."""
    if set_dir("transformer"):
        return True
    index = REF_TRANSFORMER / "model.safetensors.index.json"
    if not (index.is_file() and (REF_TRANSFORMER / "config.json").is_file()):
        return False
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    return all((REF_TRANSFORMER / s).is_file() for s in shards)


def ref_ready():
    """The Ref2VA DiT and the converted Turbo LoRA are on disk."""
    return ref_dit_ready() and adapter_ready(REF_TURBO)


# ---------------------------------------------------------------- pictures (P-Image-OSS on the H3 model)
# P-Image-OSS (PrunaAI, the Colab version's picture model) is MiniMax-H3's FL2VA transformer with a LoRA, a
# Qwen3-VL-4B text encoder and a single-frame VAE decoder. The engine runs it on the same INT8 DiT and W8A8 store as
# the video fast path (scripts/generate_image.py). Jobs are planned by h3graph.plan_picture exactly as on Colab:
# size key -> long side (default "2K"), aspect "auto" follows picture 1, @圖片N mentions, picture 1 is the one edited,
# up to 8 pictures; the checkpoint's 8-step grid, no CFG.
IMAGE_DIR = MODELS / "P-Image-OSS"
IMAGE_ASSETS = [  # (folder under models/, repo, revision, include patterns, files that must exist)
    ("P-Image-OSS", "PrunaAI/P-Image-OSS", "e6030847022639fea1ca0a52cf7f945ba5ae8d07",
     ["text_encoder/*", "text_connector/*", "tokenizer/*", "processor/*", "vae/*", "LICENSE", "LICENSE-APACHE",
      "NOTICE"],
     ["text_encoder/config.json", "text_encoder/model.safetensors.index.json", "text_connector/config.json",
      "text_connector/diffusion_pytorch_model.safetensors", "tokenizer/tokenizer.json",
      "processor/processor_config.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]),
]
IMAGE_LORA_SOURCE = {"repo": "PrunaAI/P-Image-OSS-Comfy", "revision": "177745a635feb2f0adf3db3693297cb63fea3dda",
                     "file": "loras/p-image-oss_lora_bf16.safetensors",
                     "sha256": "0e9013ae2873e3415dcb7bb59a9677293bdbdb6f663e138a79bb9bdced00ea61"}
# the same LoRA in the engine's PEFT layout (scripts/convert_p_image_lora.py, deterministic: the hash is checked)
IMAGE_LORA = MODELS / "P-Image-OSS-LoRA-PEFT" / "p-image-oss-lora-peft.safetensors"
IMAGE_LORA_SHA256 = "6a422fe6ed7fa188e1fa4b8024110e3d07d07189e6b1cb911a3f20ded594602e"
IMAGE_OFFICIAL_DIT = "MiniMax-H3 FL2VA + Argus calibrated INT8 DiT (W8A8 store)"
IMAGE_WEIGHTS = f"{IMAGE_OFFICIAL_DIT} + P-Image-OSS LoRA, Qwen3-VL-4B text encoder and image VAE decoder (PrunaAI)"
# Optional: a W8A8 store built from P-Image-OSS's own merged BF16 transformer (engine scripts/build_p_image_w8a8.py
# --device cpu; the engine's p_image_assets.json pins its digest). No run-time LoRA. Against diffusers on the same noise
# (five cases) its first forward is 5.3 % off on average vs 6.1 % for the LoRA route; image PSNR 29.3 vs 28.5 dB.
IMAGE_MERGED = MODELS / "P-Image-OSS-W8A8"
IMAGE_MERGED_DIGEST = "d673671ae7d3a1e288b95f83f17fe67b2dfcbe9984ba9614e709c60c85b4622e"
IMAGE_MERGED_WEIGHTS = ("P-Image-OSS merged transformer (W8A8 store) + MiniMax-H3 FL2VA, Qwen3-VL-4B text encoder and "
                        "image VAE decoder (PrunaAI)")
_merged_ok = {}


def image_merged_ready():
    """The merged store is used only when its block list matches the pinned digest (checked once per manifest)."""
    manifest = IMAGE_MERGED / "w8a8_manifest.json"
    if not manifest.is_file():
        return False
    key = manifest.stat().st_mtime_ns
    if key not in _merged_ok:
        try:
            m = json.loads(manifest.read_text(encoding="utf-8"))
            rows = sorted((e["file"], e["sha256"], int(e["bytes"])) for sec in ("blocks", "refiner")
                          for e in m.get(sec, {}).values())
            digest = hashlib.sha256("".join(f"{f} {h} {b}\n" for f, h, b in rows).encode()).hexdigest()
            _merged_ok[key] = digest == IMAGE_MERGED_DIGEST and all(
                (IMAGE_MERGED / f).is_file() and (IMAGE_MERGED / f).stat().st_size == b for f, _, b in rows)
        except (OSError, ValueError, KeyError):
            _merged_ok[key] = False
    return _merged_ok[key]
IMAGE_SIGMAS = 8  # DiT forwards: the checkpoint's own 8-step grid
# Wall clock, measured 2026-12-21, 8 forwards, warm. Seconds per forward = a + b*r + c*r^2 (r = packed rows / 1000).
# The 24 GB M6 (blocks streamed) with the engine's prefetch overlapping the reads (the engine's prefetch-overlap fix): 1,061 rows 2.91 s
# (n=4, totals 27.4-27.5 s), 4,135 rows 8.84 s (n=3, totals 79.6-80.4 s) measured; 16,993 rows 59.4 s inferred (66.9 s
# measured before that fix, x0.93 as at 2K, less the 2.86 s read stall per forward). Before the fix: 4.94 / 11.91 s at
# 1,061 / 4,135 rows. A Mac that keeps every block loaded (M5 Ultra, 256 GB, merged store) has its own fit: 1,061 /
# 4,133 / 7,262 / 9,193 / 14,267 rows took 0.52 / 1.56 / 3.09 / 4.23 / 8.09 s per forward. Fixed part: text encoder,
# loads and the decode (grows with the canvas), plus per edit picture its VAE encode and vision tower.
IMAGE_STEP_FIT = (1.422, 1.2737, 0.1258)
IMAGE_STEP_FIT_RESIDENT = (0.255, 0.2257, 0.02267)
# the M6 with 10 GB of blocks kept loaded (up to IMAGE_STREAM_RESIDENT_ROWS): 1,061 rows 2.49 s per forward (total
# 24.0 s, n=1); the streamed fit, 0.425 s lower
IMAGE_STEP_FIT_STREAM_RESIDENT = (0.997, 1.2737, 0.1258)
# (base s, s per canvas megapixel, s per edit-picture megapixel: its VAE encode + vision tower). M6 before the prefetch fix: 2K
# single edit (9,193 rows) 281.7 s, 30.18 s per forward, encode 25.9 s for 4.2 MP; eight 1 MP pictures (16,993 rows)
# 66.9 s per forward, encode 42.5 s + text 11.6 s. M5 Ultra resident: 2K T2I 16.6 s, 2.7K 30.8 s, 2K single
# edit 46.0-47.9 s, 2K two-picture edit 84.7 s.
IMAGE_FIXED = {"m6": (3.0, 1.6, 6.5), "resident": (1.2, 0.65, 2.0)}
# Row budget, measured on the 24 GB M6 (16 GB MLX limit): peak 9.6 GB at 9,193 rows, 11.7 GB at 16,993, 14.4 GB at
# 29,395 (2.7K canvas + 8 pictures, the largest job the planner can make with 1 MP references; 144 s per forward).
# About 0.22 GB per 1,000 rows, so 32,000 rows is about 15 GB (inferred); 40,000 would pass the MLX limit.
IMAGE_MAX_ROWS = 32000
IMAGE_VISION_PIXELS = 1_000_000
# Pictures 2..N (the references; picture 1 is the one edited and keeps the canvas area) enter the VAE at up to 1 MP,
# the size the vision tower already sees them at (engine --extra-ref-max-pixels). Eye-checked at 1:1 in three 2K edits:
# a hat (M5 Ultra 84.7 -> 59.3 s), a person seated into a scene (85.3 -> 59.4 s) and a background swap where picture 2
# fills the whole frame (M6 467.6 -> 336.9 s): same identity, same detail. A four-picture edit (M6, 496 s, 10.2 GB)
# placed all four. The Colab graph uses the canvas area for every picture.
IMAGE_EXTRA_REF_PIXELS = 1_048_576
# bit-identical speed switches of the engine (the fast path's), the W8A8 block prefetch and the DiT buffer cache, and
# the W8A8 image decoder with 16 tiles per batch (2K latent on the M5 Ultra, n=3: 2.94 s vs 9.85 s, 54.2 dB vs the
# bfloat16 decoder), its converted weights kept in cache/image-vae (bit-identical to converting each run)
IMAGE_SPEED = ["--lora-fused-qkv", "--lora-fused-swiglu", "--lora-fused-residual", "--adaln-affine-metal",
               "--sdpa-out-concat", "--w8a8-prefetch", "--dit-cache-mb", "6144", "--vae-w8a8", "fused",
               "--vae-batch-tiles", "16",
               # the DiT's fc2 as 2 K-slices plus one exact reduction, same bits (engine --w8a8-fc2-split-k)
               "--w8a8-fc2-split-k", "2"]


def chip_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


# SDPA over all 56 heads in one call vs one head per call (engine --sdpa-serial-heads 0/1), attention alone per block
# (engine scripts/bench_sdpa_heads.py, 2026-12-21): on the M6 one call is faster up to ~7k rows (1,061 rows 3.0 vs 4.3 ms,
# 4,133 rows 29.8 vs 35.9), even at 7-9k, and slower above (14,300 rows 457 vs 352, 20,000 rows 1,117 vs 758); on the
# M5 Ultra one call is faster at every size measured (1,061-20,000 rows, 1.1-3.3x). Same output either way.
IMAGE_SDPA_ONE_CALL_ROWS = 8000


def image_sdpa_heads(rows, chip=None):
    chip = chip_name() if chip is None else chip
    return "0" if rows < IMAGE_SDPA_ONE_CALL_ROWS or "Ultra" in chip else "1"


# Reference clips with the W8A8 blocks loaded and one attention call, against streamed blocks and one head per call: M5 Ultra
# 256 GB, 704x1280, 5 s, one picture (35,254 packed rows, dit_rows 34,276), back to back, one run each, 2026-12-24:
# 256.0 -> 235.8 s, 51.1 -> 46.1 s per step, same mp4 and wav (md5), peak 12.6 -> 31.4 GB.
# One call is one GPU command, whose time grows with the square of the rows; macOS ends a command that runs for seconds.
# So longer clips keep one head per call. A reference clip is held to the limit by its dit_rows, as measured (its own sound
# and the text are the other rows); a text or keyframe clip by packed_rows, which leaves nothing out.
REF_ONE_CALL_MAX_ROWS = 36000
ONE_CALL_CHIP = "Apple M5 Ultra"  # the only chip it was measured on, and the only one the engine's preset uses it on


def packed_rows(plan):
    """Rows the DiT gets for a text or keyframe clip, never too few: the picture, the sound (40 latents a second, two
    channels), every keyframe twice (DiT rows, and as many vision tokens between two markers) with its label, and the prompt
    at one row per UTF-8 byte (a token is at least one byte; English has about four to a token, Chinese three to a character)."""
    frame = (plan["height"] // 32) * (plan["width"] // 32)
    label = len("<Picture 1>: ") + 2
    return (tokens_for(plan["width"], plan["height"], plan["seconds"]) + 2 * round(plan["frames"] / 24 * 40)
            + len(plan["images"]) * (2 * frame + label) + len(plan["prompt"].encode("utf-8")))


def ref_attention(plan):
    """Engine switch: all heads in one attention call on ONE_CALL_CHIP, up to the size it was measured at (same output);
    nothing on other chips. For a Ref2VA clip whose DiT blocks stay loaded, and for text and keyframe clips (later_switches):
    M5 Ultra, fast path at 864x480, blocks streamed: 22.18 -> 20.26 s, same mp4 and wav; the M6 was slower with it."""
    rows = plan["dit_rows"] if plan.get("task") == "Ref2VA" else packed_rows(plan)
    return ["--sdpa-serial-heads", "0"] if chip_name() == ONE_CALL_CHIP and rows <= REF_ONE_CALL_MAX_ROWS else []


def keep_blocks(cmd, resident):
    """DiT blocks stay loaded after their first forward, under a higher MLX limit (resident: DRIVE_RESIDENT, REF_W8A8_RESIDENT)."""
    cmd[cmd.index("--memory-limit-gb") + 1] = f"{resident['memory_limit_gb']:g}"
    cmd += ["--dit-resident-gb", f"{resident['resident_gb']:g}"]


# On a Mac with the memory, every DiT block stays loaded for the whole job (engine --stream-block-group-size 50) instead
# of being read again for each block of each step; on the 24 GB Mac they stream one at a time under a 16 GB MLX limit.
IMAGE_RESIDENT_MIN_GB = 96
IMAGE_RESIDENT_LIMIT_GB = 120
# Where the blocks stream (24 GB M6, 16 GB MLX limit), engine --dit-resident-gb 10 keeps the first 10 GB of streamed
# blocks loaded after their first forward; output md5-equal to off. With the prefetch overlapping the reads (the engine's
# prefetch fix) it only pays while a block's work is shorter than its ~55 ms read: M6 1,061 rows 2.91 -> 2.49 s per forward
# (27.4 -> 24.0 s, peak 8.1 -> 12.5 GB). Larger pictures hide the read behind their work (inferred from the block
# times: about 45 ms at 1,061 rows, 180 ms at 4,135), so they keep streaming. The engine's --w8a8-tile 128/64/4/2 is
# not used: with the prefetch fix it was slower at 2K (8.84 -> 9.6 s per forward) and equal at 1K.
IMAGE_STREAM_RESIDENT_GB = "10"
IMAGE_STREAM_RESIDENT_ROWS = 1600
IMAGE_STREAM_RESIDENT_MIN_GB = 24


def image_memory_flags(total_gb=None, rows=0):
    total_gb = total_memory_gb() if total_gb is None else total_gb
    if total_gb and total_gb >= IMAGE_RESIDENT_MIN_GB:
        return ["--stream-block-group-size", "50", "--memory-limit-gb",
                str(min(IMAGE_RESIDENT_LIMIT_GB, int(total_gb * 0.5))), "--block-async-eval"]
    flags = ["--memory-limit-gb", "16"]
    if total_gb and total_gb >= IMAGE_STREAM_RESIDENT_MIN_GB and rows <= IMAGE_STREAM_RESIDENT_ROWS:
        flags += ["--dit-resident-gb", IMAGE_STREAM_RESIDENT_GB]
    return flags


def image_engine_ready():
    """The pinned engine has the image path (its scripts; an older pin does not)."""
    return all((ENGINE / "scripts" / f).is_file() for f in ("generate_image.py", "convert_p_image_lora.py"))


def image_on_set():
    """A set with a DiT of its own draws its pictures on it: that DiT, its store and the P-Image-OSS LoRA. The merged store
    is the official DiT with that LoRA inside, so it never goes with a set. M5 Ultra, 1,056 rows: 0.55 s per forward
    against 0.48 with the merged store."""
    return bool(set_dir("transformer"))


def image_ready():
    """The P-Image-OSS files (every text-encoder shard its index names) and one DiT route: the merged W8A8 store when
    it verifies, else the converted LoRA with the FL2VA W8A8 store. The merged route needs no LoRA files at all; a set
    with its own DiT needs the LoRA."""
    if not image_engine_ready():
        return False
    for folder, _, _, _, need in IMAGE_ASSETS:
        if not all((MODELS / folder / f).is_file() for f in need):
            return False
    index = p_image() / "text_encoder" / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    if not all((index.parent / s).is_file() for s in shards):
        return False
    if image_on_set():
        return IMAGE_LORA.is_file()  # the set's own store: read_set looked at it
    return image_merged_ready() or (IMAGE_LORA.is_file() and not fast_w8a8_missing())


def size_within_area(width, height, pixels):
    """ComfyUI's PH3ImageConditioning rule (the engine's default): scale down only, sides to multiples of 32."""
    scale = min(1.0, (pixels / (width * height)) ** 0.5)
    return tuple(max(32, round(side * scale / 32) * 32) for side in (width, height))


def image_rows(prompt, ref_sizes, width, height):
    """Packed DiT rows of a picture job: prompt tokens (about one per 3 UTF-8 bytes), 4 discarded audio rows, the
    canvas (one row per 32x32 pixels) and, per picture, its latent rows at up to the canvas area and its vision block
    at up to 1 MP in the text stream."""
    rows = len(prompt.encode("utf-8")) // 3 + 4 + (width // 32) * (height // 32)
    for n, (w, h) in enumerate(ref_sizes):
        rw, rh = size_within_area(w, h, width * height if n == 0 else min(width * height, IMAGE_EXTRA_REF_PIXELS))
        vw, vh = size_within_area(w, h, IMAGE_VISION_PIXELS)
        rows += (rw // 32) * (rh // 32) + (vw // 32) * (vh // 32) + 8
    return rows


def image_estimate_s(rows, steps=IMAGE_SIGMAS, pixels=2048 * 2048, picture_pixels=0, resident=None,
                     stream_resident=None):
    """Wall clock from the measured fit (see IMAGE_STEP_FIT); resident = every block loaded (a Mac with 96 GB+),
    stream_resident = blocks streamed with 10 GB of them kept loaded (the 24 GB Mac, small jobs)."""
    flags = image_memory_flags(rows=rows) if resident is None or stream_resident is None else []
    resident = "--block-async-eval" in flags if resident is None else resident
    stream_resident = "--dit-resident-gb" in flags if stream_resident is None else stream_resident
    a, b, c = (IMAGE_STEP_FIT_RESIDENT if resident else
               IMAGE_STEP_FIT_STREAM_RESIDENT if stream_resident else IMAGE_STEP_FIT)
    r = rows / 1000
    per_step = a + b * r + c * r * r
    base, per_mp, per_picture_mp = IMAGE_FIXED["resident" if resident else "m6"]
    return base + per_mp * pixels / 1e6 + per_picture_mp * picture_pixels / 1e6 + steps * per_step


def plan_image(job, base, rng=None, batch_ids=()):
    """A picture job through h3graph.plan_picture (the Colab planner): {"skip": reason}, a deferred plan (a picture
    comes from an earlier job of this batch that has not run yet), or the engine plan."""
    if not image_ready():
        return {"skip": SKIP["image"] if image_engine_ready() else SKIP["image_engine"]}
    base = Path(base or ".")
    work = base / ".h3mac" / "refs"
    work.mkdir(parents=True, exist_ok=True)
    items, ignored, deferred = [], [], False
    for n, ref in enumerate(job.get("inputs") or []):
        path, produced = batch_file(ref, base, batch_ids)
        if path is None:
            if produced:
                deferred = True
                continue
            return {"skip": f"inputs：{ref} 找不到"}
        if media_kind(path) != "image":
            ignored.append(Path(path).name)
            continue
        try:
            items.append(ref_item(path, work, f"{job['id']}_in{n}"))
        except ValueError as e:
            return {"skip": str(e)}
    if deferred:
        w, h = G.image_dims(job.get("aspect", "auto"), job.get("size", "2K"), [])
        return {"deferred": True, "type": "image", "task": "Edit", "width": w, "height": h, "mode": "image",
                "steps": IMAGE_SIGMAS + 1, "warnings": [],
                "estimate_s": image_estimate_s(3 * (w // 32) * (h // 32), pixels=w * h, picture_pixels=w * h)}
    try:
        g = G.plan_picture(job, items, rng=rng)
    except ValueError as e:
        return {"skip": str(e)}
    width, height = g["width"], g["height"]
    rows = image_rows(g["final_prompt"], [(i["width"], i["height"]) for i in g["refs"]], width, height)
    if rows > IMAGE_MAX_ROWS:
        return {"skip": f"這張圖約 {rows:,} 列（畫布 {width}×{height}、{len(g['refs'])} 張參考圖），超過 Mac 版量過的"
                        f"上限 {IMAGE_MAX_ROWS:,} 列：size 改小（例如 1.3K）或少放幾張參考圖再試，或改用 Colab。"}
    warnings = []
    if ignored:
        warnings.append("inputs 裡不是圖片的素材沒有用到（生圖只吃圖片）：" + "、".join(ignored))
    unused = [i["name"] for i in items if not any(i is r for r in g["refs"])]
    if unused:
        warnings.append("inputs 裡沒有用 @ 點名的圖片沒有用到：" + "、".join(unused))
    return {"type": "image", "task": g["task"], "mode": "image", "width": width, "height": height, "seed": g["seed"],
            "prompt": g["final_prompt"], "images": [i["path"] for i in g["refs"]], "size": g["size"], "rows": rows,
            "steps": IMAGE_SIGMAS + 1, "warnings": warnings,
            "estimate_s": image_estimate_s(rows, pixels=width * height, picture_pixels=sum(
                a * b for a, b in (size_within_area(i["width"], i["height"], width * height if n == 0 else
                                                    min(width * height, IMAGE_EXTRA_REF_PIXELS))
                                   for n, i in enumerate(g["refs"]))))}


def image_shared_flags(rows):
    """Engine flags every picture of a run shares (weights, caches, speed switches); rows = the largest picture."""
    cmd = ["--p-image", str(p_image()),
           "--checkpoint", str(MODELS / "MiniMax-H3" / "FL2VA"),
           "--transformer", str(set_dir("transformer") or MODELS / "MiniMax-H3-MLX-Argus-Calibrated-INT8"),
           *(["--w8a8-weights", str(IMAGE_MERGED)] if image_merged_ready() and not image_on_set()
             else ["--lora", str(IMAGE_LORA), "--w8a8-weights", str(set_dir("w8a8") or MODELS / FAST_W8A8)]),
           "--memory-pressure-guard",
           "--max-rows", str(IMAGE_MAX_ROWS),
           "--adaln-disk-cache", str(CACHE / "adaln"), "--video-vae-param-cache", str(CACHE / "vae-param"),
           "--image-vae-cache", str(CACHE / "image-vae")]
    return cmd + image_memory_flags(rows=rows) + IMAGE_SPEED + ["--sdpa-serial-heads", image_sdpa_heads(rows),
                                                       "--extra-ref-max-pixels", str(IMAGE_EXTRA_REF_PIXELS)]


def image_engine_cmd(plan, output, report, prompt_file):
    """The image engine command line: the DiT, its W8A8 store and the fast path's bit-identical speed switches."""
    cmd = [str(PY), str(ENGINE / "scripts" / "generate_image.py"),
           "--prompt-file", str(prompt_file),
           "--width", str(plan["width"]), "--height", str(plan["height"]), "--seed", str(plan["seed"]),
           "--out", str(output), "--json", str(report)]
    with using_model(plan.get("model")):
        cmd += image_shared_flags(plan["rows"])
    for path in plan["images"]:
        cmd += ["--image", str(Path(path).resolve())]
    return cmd


# Consecutive picture jobs of a batch run in one engine process (engine --batch): the text encoder, the DiT and the
# decoder load once, stage by stage, so only one is resident at a time (the single-picture peak). Each picture
# reseeds before its own draws: its PNG is byte-identical to a run of that job alone (M5 Ultra, 1K/2K/2K edit/2K,
# two batches). Four pictures: 91.2 s as separate runs, 80.8 s as one batch; a 1K picture inside a batch 3.7 s.
IMAGE_BATCH_MAX = 8


def image_batch_engine_cmd(plans, batch_file):
    with using_model(plans[0].get("model")):  # the same for all of them: run() starts another process for another set
        return [str(PY), str(ENGINE / "scripts" / "generate_image.py"), "--batch", str(batch_file)] + image_shared_flags(
            max(p["rows"] for p in plans))


def image_weights(plan) -> str:
    """results.json "weights" of a picture: the DiT that drew it and the text encoder that read the prompt."""
    with using_model(plan.get("model")):
        ours, dit = set_dir("p-image"), set_dir("transformer")
    label = (IMAGE_WEIGHTS.replace(IMAGE_OFFICIAL_DIT, f"{M.title(dit)} (W8A8 store)") if dit else
             IMAGE_MERGED_WEIGHTS if image_merged_ready() else IMAGE_WEIGHTS)
    return label.replace("Qwen3-VL-4B text encoder", f"Qwen3-VL-4B text encoder with the changes of {M.title(ours)}") if ours else label


def image_result(plan, started, seconds_used, log):
    return {"type": "image", "started": started, "seconds_used": seconds_used, "seed": plan["seed"],
            "final_prompt": plan["prompt"][:4000], "task": plan["task"], "width": plan["width"],
            "height": plan["height"], "size": plan["size"], "pictures": len(plan["images"]), "rows": plan["rows"],
            "steps": IMAGE_SIGMAS, "peak_memory_gb": peak_memory_gb(log), "model": plan.get("model", M.OFFICIAL),
            "weights": image_weights(plan),
            "engine": f"minimax-h3-mac@{ENGINE_COMMIT[:12]}"}


def finish_image(jid, plan, res, tmp, report, out_dir):
    """A picture the engine wrote: size-checked, its stage timings attached, copied into out/<id>.png."""
    size = image_size(tmp)
    if size != (plan["width"], plan["height"]):
        return dict(res, status="error", error=f"圖片大小 {size} 和計畫的 {plan['width']}×{plan['height']} 不一樣")
    try:
        res["timings"] = json.loads(report.read_text(encoding="utf-8")).get("seconds")
    except (OSError, ValueError):
        pass
    dst = out_dir / f"{jid}.png"
    shutil.copy(tmp, dst)
    res.update(status="done", file=dst.name, bytes=dst.stat().st_size)
    if plan["warnings"]:
        res["warning"] = "；".join(plan["warnings"])
    return res


def run_image_batch(jobs, plans, work, out_dir, t_batch, lock_fd=None, on_done=None):
    """Several pictures in one engine process (--batch). Each one is finished as soon as its PNG and report exist;
    on_done(job_id, result) is called right then. Returns {job_id: result}."""
    first = jobs[0]["id"]
    log, batch_file = work / f"{first}.batch.log", work / f"{first}.batch.json"
    items, files = [], {}
    for j in jobs:
        jid, plan = j["id"], plans[j["id"]]
        tmp, report, prompt_file = work / f"{jid}.png", work / f"{jid}.image.json", work / f"{jid}.prompt.txt"
        prompt_file.write_text(plan["prompt"], encoding="utf-8")
        tmp.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
        items.append({"prompt_file": str(prompt_file), "width": plan["width"], "height": plan["height"],
                      "seed": plan["seed"], "images": [str(Path(x).resolve()) for x in plan["images"]],
                      "out": str(tmp), "json": str(report)})
        files[jid] = (tmp, report)
    batch_file.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    cmd = ["/usr/bin/time", "-l"] + image_batch_engine_cmd([plans[j["id"]] for j in jobs], batch_file)
    (work / f"{first}.batch.cmd.json").write_text(json.dumps(cmd, ensure_ascii=False, indent=1), encoding="utf-8")
    results, t0 = {}, time.time()
    mark = t0

    def collect(final=False):
        nonlocal mark
        for j in jobs:
            jid = j["id"]
            tmp, report = files[jid]
            if jid not in results and report.is_file() and tmp.is_file():
                # The engine's own time for this picture (its stages; the shared loads count for the first one). The
                # PNGs of a stage-by-stage batch all appear in its last seconds, so the time between them says nothing.
                try:
                    own = float(json.loads(report.read_text(encoding="utf-8"))["seconds"]["total"])
                except (OSError, ValueError, KeyError, TypeError):
                    if not final:
                        continue  # report still being written: the next look picks it up
                    own = time.time() - mark  # the engine has exited and left no readable time
                now = time.time()
                res = image_result(plans[jid], mark, round(own, 1), log)
                res["batch"] = {"with": [x["id"] for x in jobs], "process_seconds": None}
                results[jid] = finish_image(jid, plans[jid], res, tmp, report, out_dir)
                mark = now
                if on_done:
                    on_done(jid, results[jid])

    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                pass_fds=(lock_fd,) if lock_fd is not None else (), start_new_session=True,
                                env=dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"))
        try:
            while True:
                try:
                    proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    collect()
                    current = next((j["id"] for j in jobs if j["id"] not in results), first)
                    say(f"…{(time.time() - t_batch) / 60:.1f} 分鐘　正在做：{current}（"
                        f"{last_status(log, skip_time=True) or '載入中'}）")
        except BaseException:
            for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                try:
                    os.killpg(proc.pid, sig)
                    proc.wait(wait)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
            raise
    collect(final=True)
    peak, total = peak_memory_gb(log), round(time.time() - t0, 1)
    tail = Path(log).read_text(encoding="utf-8", errors="replace")[-1500:]
    # what no picture's own time covers (interpreter start, imports) goes to the first picture, as the shared loads do,
    # so the pictures' seconds_used add up to the process
    done = [j["id"] for j in jobs if j["id"] in results and results[j["id"]].get("status") == "done"]
    if done:
        rest = round(total - sum(results[k]["seconds_used"] for k in done), 1)
        if rest > 0:
            results[done[0]]["seconds_used"] = round(results[done[0]]["seconds_used"] + rest, 1)
    for j in jobs:
        jid = j["id"]
        if jid in results:
            results[jid]["peak_memory_gb"] = peak
            results[jid]["batch"]["process_seconds"] = total
        else:
            results[jid] = dict(image_result(plans[jid], mark, 0.0, log), status="error",
                                 error=f"引擎結束碼 {proc.returncode}（同一批的 {len(jobs)} 張一起跑）：{tail}")
            if on_done:
                on_done(jid, results[jid])
    return results


def run_image_job(j, plan, work, out_dir, t_batch, lock_fd=None):
    """One picture: the engine under /usr/bin/time -l, progress every 10 s, the PNG decode-checked into out/."""
    jid = j["id"]
    log, report, tmp = work / f"{jid}.log", work / f"{jid}.image.json", work / f"{jid}.png"
    prompt_file = work / f"{jid}.prompt.txt"
    prompt_file.write_text(plan["prompt"], encoding="utf-8")
    cmd = ["/usr/bin/time", "-l"] + image_engine_cmd(plan, tmp, report, prompt_file)
    (work / f"{jid}.cmd.json").write_text(json.dumps(cmd, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.unlink(missing_ok=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                pass_fds=(lock_fd,) if lock_fd is not None else (), start_new_session=True,
                                env=dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"))
        try:
            while True:  # wake when the engine exits (a picture takes seconds), report every 10 s meanwhile
                try:
                    proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    say(f"…{(time.time() - t_batch) / 60:.1f} 分鐘　正在做：{jid}（{last_status(log, skip_time=True) or '載入中'}）")
        except BaseException:
            for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                try:
                    os.killpg(proc.pid, sig)
                    proc.wait(wait)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
            raise
    res = image_result(plan, t0, round(time.time() - t0, 1), log)
    if proc.returncode != 0 or not tmp.is_file():
        tail = Path(log).read_text(encoding="utf-8", errors="replace")[-1500:]
        return dict(res, status="error", error=f"引擎結束碼 {proc.returncode}：{tail}")
    return finish_image(jid, plan, res, tmp, report, out_dir)


def too_many_pixels(job, width, height):
    return f"{job.get('resolution')} 是 {width}×{height}，超過 H3 的畫布上限（768×1344 像素），引擎不收。改用 720P 以下。"


def plan_job(job, profile, rng=None, base=None, batch_ids=()):
    """What this Mac does with one manifest job: {"skip": reason} or the full engine plan, plus warnings. "model" in the plan:
    the set it runs on, only when it is not the official one."""
    with using_model(job_model(job)) as ours:
        if ours and ours["problems"]:
            return {"skip": not_whole(ours)}
        plan = plan_for_m6(job, profile, rng, base, batch_ids)
        if "estimate_s" in plan and job.get("type") != "image":
            plan["estimate_s"] = here_s(plan["estimate_s"])
        if "skip" not in plan:
            plan["warnings"] += no_effect(job)
    return dict(plan, model=ours["name"]) if ours and "skip" not in plan else plan


def no_effect(job):
    """What to say about "quick" and "from_clip" in a job where they do nothing. A video job says itself why it is not quick."""
    if job.get("type") != "video":
        asked = "／".join(k for k in ("quick", "from_clip") if job.get(k))
        return [f"{asked} 只對影片有作用，這一個照平常的做法"] if asked else []
    if job.get("from_clip") and not (job.get("mode") in ("frames", "first_last") and job.get("first")):
        return ["from_clip: true 只用在有首格（first）的 frames 片段：這一段照平常的做法"]
    return []


def plan_for_m6(job, profile, rng, base, batch_ids):
    """plan_job with the time of a clip or a voice line as the 24 GB M6 takes it, inside using_model()."""
    t, mode = job.get("type"), job.get("mode", "ref")
    why = steps_refused(job, profile)
    if why:
        return {"skip": why}
    if t == "tts":
        return plan_tts(job, base, profile, rng, batch_ids)
    if t == "image":
        return plan_image(job, base, rng, batch_ids)
    if t != "video":
        return {"skip": SKIP[t]}
    if not isinstance(job.get("quick", False), bool):
        return {"skip": "quick 只能寫 true 或 false（true：比較快的試拍，臉和聲音比較粗）"}
    if job.get("drive_audio"):
        return plan_drive_job(job, profile, rng, base, batch_ids)
    if mode not in ("text", "frames", "first_last", "ref"):
        return {"skip": f"未知的 mode：{mode}"}
    if not isinstance(job.get("from_clip", False), bool):
        return {"skip": "from_clip 只能寫 true 或 false（true：首格是前一支片子的最後一格）"}
    p = dict(PROFILES[profile])
    warnings = []
    images, task, prompt = [], "T2VA", job["prompt"]
    refs = None
    if mode == "ref":
        if not ref_ready():
            return {"skip": SKIP["ref"]}
        refs, why = plan_ref(job, base, profile, rng, batch_ids)
        if why:
            return {"skip": why}
        if refs.get("deferred"):
            seconds = float(job.get("seconds", 10))
            est = (waiting_estimate(job, refs["videos"], refs["width"], refs["height"], seconds, p["steps"])
                   or estimate_seconds(refs["width"], refs["height"], seconds, p["steps"]) + KEYFRAME_FIXED_S)
            return {"deferred": True, "width": refs["width"], "height": refs["height"], "seconds": seconds,
                    "frames": frames_for(seconds), "steps": p["steps"], "profile": p, "estimate_s": est,
                    "warnings": waiting_too_large(job, refs["videos"], refs["width"], refs["height"], seconds, est),
                    "mode": mode, "task": "Ref2VA"}
        width, height, seed, task, prompt = refs["width"], refs["height"], refs["seed"], "Ref2VA", refs["final_prompt"]
        if refs.get("unused_inputs"):
            warnings.append("inputs 裡沒有用 @ 點名的素材沒有用到：" + "、".join(refs["unused_inputs"]))
    elif mode == "text":
        width, height = canvas(job, profile)
        seed = G.pick_seed(job.get("seed"), rng)
    else:
        pending = [job[a] for a in ("first", "last") if str(job.get(a) or "").startswith("@")
                   and str(job[a])[1:] in batch_ids
                   and (batch_unready(str(job[a])[1:]) or keyframe_file(job[a], base) is None)]
        if pending:  # a picture an image job of this batch has not made yet: planned again right before it runs
            seconds = float(job.get("seconds", 10))
            width, height = canvas(job, profile, start_picture_size(str(job.get("first") or job.get("last")), base, batch_ids))
            if width * height > MAX_PIXELS:
                return {"skip": too_many_pixels(job, width, height)}
            anchors = [(None, a) for a in ("first", "last") if job.get(a)]
            if job.get("fast") is False and p["steps"] < PROFILES["quality"]["steps"]:   # as below, when it is planned
                p = dict(PROFILES["quality"], resolution=p["resolution"])
            est = clip_estimate_s(width, height, seconds, p["steps"], len(anchors), str(job.get("prompt") or ""), bool(job.get("last")))
            return {"deferred": True, "width": width, "height": height, "seconds": seconds,
                    "frames": frames_for(seconds), "steps": p["steps"], "profile": p, "mode": mode, "task": "FL2VA",
                    "warnings": [], "estimate_s": est}
        kplan, images = plan_keyframes(job, base, profile, rng, frames_for(job.get("seconds", 10)) / 24)
        if images is None:
            return {"skip": kplan}
        width, height, seed, task, prompt = (kplan["width"], kplan["height"], kplan["seed"], kplan["task"],
                                             kplan["final_prompt"])
    if width * height > MAX_PIXELS:
        return {"skip": too_many_pixels(job, width, height)}
    seconds = float(job.get("seconds", 10))
    frames = frames_for(seconds)
    if abs(frames / 24 - seconds) > 0.25:
        warnings.append(f"實際長度 {frames / 24:.2f} 秒（{frames} 格）：引擎把影格數補到 17n+5")
    fast = refs is None and not images and takes_fast_path(job, profile, p, width, height, frames)
    if job.get("steps") == 2 and not fast:
        return {"skip": "steps: 2 " + ("要用快速路徑的兩份權重（跑 setup 會準備），也不能設 H3MAC_FAST_PATH=0"
                                       if fast_clip(width, height, frames) else "只用在 480P 或 720P、5～10 秒的純文字")
                        + "：請拿掉 steps，或寫 4"}
    measured = mode == "text" and profile == "preview" and (width, height) in FAST_DRAFT_OLD and frames == 124
    quick = bool(job.get("quick")) and fast and measured
    if job.get("quick") and not quick:
        warnings.append("quick: true 要用快速路徑的兩份權重（跑 setup 會準備），也不能設 H3MAC_FAST_PATH=0 或 fast: false：這一段照平常的做法"
                        if measured else QUICK_ONLY)
    import h3mac_audio as A
    if seconds < 5:
        warnings.append("短於 5 秒：引擎文件只寫 5–15 秒，短片沒有在這台 Mac 上驗證過")
    if (seconds > 5.5 or width * height > 864 * 480) and not fast:
        kept, large = refs is not None and keeps_ref_blocks(), tokens_for(width, height, seconds) > FAST_TIMED_ROWS
        if kept:
            peak = "參考片段峰值 5 秒約 36 GB、720P 15 秒約 45 GB"
        elif A.big_mac(sys.modules[__name__]) and fast_parts_on():
            top = tokens_for(width, height, seconds) <= tokens_for(1280, 704, 10)
            peak = ("720P 10 秒峰值約 30 GB" if top else "") if large else "720P 5 秒或 480P 10 秒峰值約 18 GB"
            if refs is None and not images and set_dir("transformer"):   # its blocks stay loaded (engine_cmd): 28.7 GB for 480P 5 s, no larger one timed
                peak = ""
        else:
            peak = "" if large else "720P 5 秒或 480P 10 秒峰值約 11 GB"
        warnings.append(f"{width}×{height}、{frames / 24:.1f} 秒：" + (f"這台 Mac 只量過這種大小的時間與記憶體（{peak}）" if peak else
                        "這麼大的片段沒有在這種 Mac 上量過，時間是推算的，記憶體不知道夠不夠") + "，成品畫質只在 480P／5 秒驗證過，做好先看一下")
    if fast and tokens_for(width, height, seconds) > FAST_TIMED_ROWS and not A.big_mac(sys.modules[__name__]):
        warnings.append(f"{width}×{height}、{frames / 24:.1f} 秒：720P 10 秒在 24 GB 的 M6 上記憶體峰值 18.9 GB（5 秒 11.7 GB），先關掉其他吃記憶體的程式；"
                        "時間是推算的，720P 10 秒的只量過一次，約 25 分鐘，當時還有別的工作在跑")
    if job.get("intensity", "off") != "off":
        warnings.append(f"intensity={job['intensity']}：動作 LoRA（Combat／Motion_Repair／SPEED）只有 ComfyUI 版有，"
                        "這一段照 off 生成")
    if "model_set" in job:
        warnings.append(f"model_set={job['model_set']}：這是 Colab／ComfyUI 版的欄位，Mac 版不看它，這一段用 "
                        f"{IN_USE['set']['title'] if IN_USE['set'] else '官方模型'}（Mac 版換模型組寫 model）")
    if (job.get("fast") is False or job.get("steps") == 8) and p["steps"] < PROFILES["quality"]["steps"]:
        p = dict(PROFILES["quality"], resolution=p["resolution"])
        if job.get("fast") is False:
            warnings.append("fast: false：這一段用 quality 的步數")
    last = any(anchor == "last" for _, anchor in images)
    est = clip_estimate_s(width, height, seconds, p["steps"], len(images), prompt, last)
    plan = {"width": width, "height": height, "seconds": seconds, "frames": frames, "seed": seed,
            "steps": p["steps"], "profile": p, "prompt": prompt, "warnings": warnings, "mode": mode, "task": task,
            "images": images, "estimate_s": est}
    if fast:
        plan.update(fast_path=True, steps=3, estimate_s=fast_estimate_s(width, height, seconds, quick), quick=quick,
                    picture_prompt=None if quick else picture_prompt(prompt, seconds))
        if quick:
            plan["small_start"] = (*(int(x) for x in fast_draft(width, height, quick)[1].split("x")), 1)
    elif refs is None:
        plan["small_start"] = small_start(width, height, p["steps"], len(images))
        if picture_turbo(p["steps"], len(images), seconds, prompt, last):
            plan.update(picture_turbo=True, steps=PICTURE_STEPS, from_clip=job.get("from_clip", False),
                        picture_prompt=picture_prompt(prompt, seconds))
        elif picture_turbo_fits(p["steps"], len(images), seconds, prompt, last):
            warnings.append("這台沒有首尾圖專用的三步 LoRA（FL2V Turbo v1.3）：這一段改走四步，比較慢，台詞可能出現在畫面上；跑 setup 會下載並轉好")
    if refs is not None:
        extra = sum(ref_picture_rows(*image_size(path), width, height) for path in refs["images"])
        extra += sum(2 * round(min(seconds, probe(a)[1] or seconds) * 40) for a in refs["audios"])
        extra += sum(ref_video_rows(vw, vh, vsecs, vsound, width, height, seconds)
                     for _, vw, vh, vsecs, vsound in refs["videos"])
        src = refs["extend_src"]
        hold_tail = (tail_for(src["path"], Path(base or ".") / ".h3mac", width, height, job.get("extend_from"))
                     if src and job.get("id") not in RUN_STATE["pixels"] else None)
        if src and not hold_tail and job.get("extend_from") == "latent" and job.get("id") not in RUN_STATE["pixels"]:
            plan["warnings"].append("extend_from 寫了 latent，但找不到原片留下的原始畫面資料（別的資料夾或別處做的、剪過，或尺寸不同）："
                                    "改用最後幾格畫面來接")
        if src and not hold_tail:
            extra += extend_rows(width, height)
        base_tokens = tokens_for(width, height, seconds)
        est = (REF_FIXED_S + estimate_seconds(width, height, seconds, p["steps"])
               + (p["steps"] - 1) * MEASURED["s_per_nfe"] * ((base_tokens + extra) ** 1.45 - base_tokens ** 1.45)
               / MEASURED["tokens"] ** 1.45
               + sum(ref_video_frames(v[3], seconds) for v in refs["videos"]) * width * height * REF_VIDEO_ENCODE_S)
        encoded = sum(ref_video_frames(v[3], seconds) for v in refs["videos"]) + (EXTEND_FRAMES if src and not hold_tail else 0)
        est = faster_estimate_s(width, height, seconds, p["steps"], len(refs["images"]), True, extra, encoded, encoded > 0) or est
        why = refs["videos"] and too_many_rows(base_tokens + extra, frames, est)
        if why:
            return {"skip": why}
        plan.update(ref_images=refs["images"], ref_audios=refs["audios"], ref_videos=[v[0] for v in refs["videos"]],
                    extend_src=src, extend_from=job.get("extend_from"), hold_tail=hold_tail, estimate_s=est)
        if refs["extend_src"]:
            plan["warnings"].append(f"延伸：開頭 {EXTEND_FRAMES} 格（{EXTEND_FRAMES / 24:.2f} 秒）是原片結尾、會切掉，"
                                    f"新的部分約 {(frames - EXTEND_FRAMES) / 24:.1f} 秒，接回原片後放在 out/")
    if int8_ready() and not plan.get("fast_path") and (refs is None or small_canvas(plan) and pictures_only(plan)):
        plan["int8"] = True
    plan["dit_rows"] = tokens_for(width, height, seconds) + (extra if refs is not None else 0)
    plan["dit_cache"] = takes_dit_cache(plan)
    return plan


def too_many_rows(rows, frames, est):
    """Why a clip with a reference video is not run: more rows than this Mac's limit; None when it fits. rows: the clip's
    and the references'."""
    rows += 2 * round(frames / 24 * 40) + 600  # + its own sound and ~600 text tokens
    import h3mac_audio as A
    big = A.big_mac(sys.modules[__name__])
    limit = REF_VIDEO_MAX_ROWS_BIG if big else REF_VIDEO_MAX_ROWS
    if rows <= limit:
        return None
    memory = "" if big else f"、記憶體約 {13.3 + (rows - 34454) * 0.35 / 1000:.0f} GB"
    return (f"參考影片讓這一段變成約 {rows:,} 列，估計約 {fmt_estimate(here_s(est))}{memory}，超過這台 Mac 的上限（{limit:,} 列）。"
            "參考影片剪短一點或只放一支、這一段 480P、5 秒以內再試，或改用 Colab。")


def waiting_too_large(job, videos, width, height, seconds, est):
    """Warnings of a clip that waits for a file of its batch: too_many_rows, said before the batch starts. Not a refusal yet:
    an input the prompt does not name is left out when the clip is planned again, and the picture may be smaller."""
    rows = waiting_rows(job, videos, width, height, seconds)[1] + tokens_for(width, height, seconds)
    why = videos and too_many_rows(rows, frames_for(seconds), est)
    return [f"輪到這一段時可能會跳過：{why}"] if why else []


def waiting_warnings(jobs, plans):
    """What to say before a batch starts about its waiting clips; their plans are made again, without these, at their turn."""
    return [f"⚠️ {j['id']}：{w}" for j in jobs if plans[j["id"]].get("deferred") for w in plans[j["id"]].get("warnings") or []]


def takes_dit_cache(plan):
    """Whether the clip is small enough for the DiT's 6 GB buffer cache: DIT_CACHE_MAX_ROWS, or REF_ONE_CALL_MAX_ROWS for a
    Ref2VA clip whose blocks stay loaded. A lip-sync clip whose blocks stream takes it at every size, as it always did."""
    if plan.get("task") == "Ref2VA" and keeps_ref_blocks():
        return plan["dit_rows"] <= REF_ONE_CALL_MAX_ROWS
    return plan.get("kind") == "drive" or plan["dit_rows"] <= DIT_CACHE_MAX_ROWS


def plan_drive_job(job, profile, rng=None, base=None, batch_ids=()):
    """plan_job for a video job with drive_audio."""
    if job.get("mode", "ref") in ("frames", "first_last") or job.get("extend"):
        try:  # plan_video words the refusal (and the way out) as the Colab route does
            G.plan_video(dict(job, seconds=job.get("seconds", 5)), drive={"kind": "audio", "name": "x", "seconds": 5},
                         extend={"width": 1, "height": 1} if job.get("extend") else None)
        except ValueError as e:
            return {"skip": str(e)}
    if not ref_ready():
        return {"skip": SKIP["drive_audio"]}
    g, why = plan_drive(job, base, profile, rng, batch_ids)
    if why:
        return {"skip": why}
    p, warnings = dict(PROFILES[profile]), []
    if job.get("fast") is False and p["steps"] < PROFILES["quality"]["steps"]:   # as in plan_job
        p = dict(PROFILES["quality"], resolution=p["resolution"])
        warnings.append("fast: false：這一段用 quality 的步數")
    if g.get("deferred"):
        seconds = min(float(job.get("seconds") or g["drive_seconds"] or 10), G.DRIVE_MAX_SECONDS)
        width, height = canvas(job, profile)
        est = (waiting_estimate(job, g["videos"], width, height, seconds, p["steps"])
               or REF_FIXED_S + estimate_seconds(width, height, seconds, p["steps"]))
        known = job.get("seconds") or g["drive_seconds"]           # else the recording is not made yet: no length to check
        return {"deferred": True, "width": width, "height": height, "seconds": seconds, "frames": frames_for(seconds),
                "steps": p["steps"], "profile": p, "estimate_s": est, "mode": job.get("mode", "ref"), "task": "Ref2VA",
                "warnings": waiting_too_large(job, g["videos"] if known else [], width, height, seconds, est)}
    width, height, seconds = g["width"], g["height"], float(g["seconds"])
    if width * height > MAX_PIXELS:
        return {"skip": f"{width}×{height} 超過 H3 的畫布上限（768×1344 像素），引擎不收。改用 720P 以下。"}
    frames = frames_for(seconds)
    if g.get("unused_inputs"):
        warnings.append("inputs 裡沒有用 @ 點名的素材沒有用到：" + "、".join(g["unused_inputs"]))
    if job.get("intensity", "off") != "off":
        warnings.append(f"intensity={job['intensity']}：動作 LoRA 只有 ComfyUI 版有，這一段照 off 生成")
    if job.get("quick"):
        warnings.append(QUICK_ONLY)
    if g["drive_seconds"] and g["drive_seconds"] > seconds + 0.05:
        warnings.append(f"錄音 {g['drive_seconds']:.2f} 秒，這一段只用前 {seconds:g} 秒（最長 {G.DRIVE_MAX_SECONDS:g} 秒）")
    if not re.search(r"<Audio \d+>", g["final_prompt"]):
        warnings.append("提示詞沒有提到 @音訊1（錄音）：嘴型照樣跟錄音走，但寫出誰在說／唱，畫面會比較對")
    rows = sum(ref_picture_rows(*image_size(i), width, height) for i in g["images"]) + 2 * round(seconds * 40)
    rows += sum(ref_video_rows(vw, vh, vsecs, vsound, width, height, seconds) for _, vw, vh, vsecs, vsound in g["videos"])
    encoded = sum(ref_video_frames(v[3], seconds) for v in g["videos"])
    est = (faster_estimate_s(width, height, seconds, p["steps"], len(g["images"]), True, rows, encoded, drive=True)
           or REF_FIXED_S + estimate_seconds(width, height, seconds, p["steps"]))
    why = g["videos"] and too_many_rows(tokens_for(width, height, seconds) + rows, frames, est)
    if why:
        return {"skip": why}
    plan = {"kind": "drive", "width": width, "height": height, "seconds": seconds, "frames": frames, "seed": g["seed"],
            "steps": p["steps"], "profile": p, "prompt": g["final_prompt"], "warnings": warnings, "mode": g["mode"],
            "task": "Ref2VA", "images": [], "ref_images": g["images"], "ref_audios": [g["drive_path"]],
            "ref_videos": [v[0] for v in g["videos"]], "extend_src": None, "drive": g["drive_path"], "estimate_s": est,
            "dit_rows": tokens_for(width, height, seconds) + rows}
    plan["dit_cache"] = takes_dit_cache(plan)
    return plan


def sized(switches, plan):
    """The switches, without the 6 GB buffer cache for a clip that is too large for it (takes_dit_cache)."""
    if plan["dit_cache"]:
        return switches
    at = switches.index("--dit-cache-mb")
    return switches[:at] + switches[at + 2:]


# A clip above DIT_CACHE_MAX_ROWS on a Mac with the memory for it (h3mac_audio.big_mac) gets a buffer cache that holds all of the
# DiT's intermediates, under a higher MLX limit. Without one the system backs every one of them with new pages, block after block:
# M5 Ultra, 864x480 10 s, 4 steps, 158 -> 115 s (system time 136 -> 19 s, peak 11.1 -> 15.6 GB); two steps with a smaller first canvas 67 -> 52 s; same mp4.
# (Two steps by size: 2 GB 60.5 s, 4 GB 55.4, 8 GB 53.2, 16 GB 51.0, 32 GB 51.5-54: 16 GB is enough up to 720P 5 s.)
BIG_CACHE_MB = 32768
BIG_CACHE_LIMIT_GB = 64


def big_cache(cmd, plan):
    import h3mac_audio as A
    if plan["dit_rows"] <= DIT_CACHE_MAX_ROWS or not fast_parts_on() or not A.big_mac(sys.modules[__name__]):
        return cmd
    limit = max(BIG_CACHE_LIMIT_GB, float(cmd[cmd.index("--memory-limit-gb") + 1]))
    for flag, value in (("--memory-limit-gb", f"{limit:g}"), ("--dit-cache-mb", str(BIG_CACHE_MB))):
        if flag in cmd:
            cmd[cmd.index(flag) + 1] = value
        else:
            cmd += [flag, value]
    return cmd


def engine_cmd(plan, output, profile_json):
    with using_model(plan.get("model")):
        cmd = clip_cmd(plan, output, profile_json)
        return cmd if plan.get("kind") == "tts" else big_cache(cmd, plan)


def clip_cmd(plan, output, profile_json):
    """The engine command line. Every switch is explicit (the engine's own presets change defaults)."""
    p = plan["profile"]
    fl2va = MODELS / "MiniMax-H3" / "FL2VA"
    cmd = [str(PY), str(ENGINE / "scripts" / "generate.py"), plan["prompt"],
           "--checkpoint", str(fl2va),
           "--transformer", str(text_dit()),
           "--text-encoder", str(text_encoder()),
           "--turbo-lora", str(MODELS / TURBO_LORA),
           "--turbo-lora-scale", "1.0",
           "--profile", "quality",  # every field it sets is overridden below
           "--steps", str(plan["steps"]),
           "--low-memory", "--stream-blocks",
           "--stream-block-group-size", str(p["group"]),
           "--block-cache" if p["block_cache"] else "--no-block-cache",
           "--memory-limit-gb", f"{p['memory_limit_gb']:g}",
           "--dense-dequant-profile", "off",
           "--video-vae-dtype", p["vae"],
           "--resolution", f"{plan['width']}x{plan['height']}",
           "--duration", f"{plan['seconds']:g}",
           "--seed", str(plan["seed"]),
           "--ffmpeg", str(ffmpeg_exe() or "ffmpeg"),
           "--require-muxed-mp4",
           "--output", str(output)]
    if os.environ.get("H3MAC_PROFILE", "").strip() == "1" and plan.get("kind") != "tts":
        # the engine's own times per operation, for whoever measures it. It synchronizes around every op, so no streamed
        # block is read while the GPU works: 32.6 instead of 26 s per step of a continued clip and 1 s of a 20 s text
        # clip (M5 Ultra), 1.7 s of an 18 s voice line (M6). Same output; nothing here reads the file
        cmd[-2:-2] = ["--forward-profile-json", str(profile_json)]
    if p["guard"]:
        cmd.append("--memory-pressure-guard")
    if plan.get("images"):
        # the vision tower lives in the BF16 text encoder (the 4-bit build drops it)
        cmd += ["--vision-encoder", str(fl2va / "text_encoder")]
        if KEYFRAME_TE == "bf16":
            cmd[cmd.index("--text-encoder") + 1] = str(fl2va / "text_encoder")
        for path, anchor in plan["images"]:
            cmd += ["--image", str(Path(path).resolve()), "--anchor", anchor]
    if plan.get("fast_path"):
        cmd[cmd.index("--turbo-lora") + 1] = str(MODELS / FAST_LORA)
        if engine_knows(CARRY_NOISE[-1:]) and not plan.get("quick"):
            cmd[cmd.index("--turbo-lora-scale") + 1] = FAST_LORA_SCALE
        cmd += [*TWO_STEP, *fast_draft(plan["width"], plan["height"], plan.get("quick")),
                "--w8a8-weights", str(text_store()), "--fc2-split-k", "4",
                *((own_sound_loudness() or LOUDNESS) if engine_knows([SOUND_FIRST]) else LOUDNESS),
                *fast_sound(plan.get("quick")), *([PICTURE_PROMPT, plan["picture_prompt"]] if plan["picture_prompt"] else []),
                *sized(fast_switches(small_canvas(plan)), plan)]
        return cmd + later_switches(cmd, plan) + encoder_switches(plan)
    if plan.get("kind") == "tts":
        import h3mac_audio as A
        me = sys.modules[__name__]
        if A.ref_w8a8_on(me) and A.big_mac(me):  # W8A8 projections on the BF16 DiT, all blocks kept
            cmd[cmd.index("--transformer") + 1] = str(ref_dit())
            cmd += A.w8a8_args(me)
            keep_blocks(cmd, A.REF_W8A8_RESIDENT)
        elif set_dir("w8a8"):
            cmd += A.w8a8_args(me) + ["--dit-resident-gb", str(TTS_SET_RESIDENT_GB)]
        else:
            cmd[cmd.index("--transformer") + 1] = str(TTS_Q4 if plan.get("q4") else REF_TRANSFORMER)
        if plan.get("q4") and "--w8a8-weights" not in cmd:
            cmd += ["--dit-resident-gb", str(TTS_Q4_RESIDENT_GB)]
        cmd[cmd.index("--turbo-lora") + 1] = str(REF_TURBO)
        cmd.remove("--require-muxed-mp4")
        cmd[cmd.index("--video-vae-dtype"):cmd.index("--video-vae-dtype") + 2] = []
        cmd += ["--audio-only", "--adaln-disk-cache", str(CACHE / "adaln"), "--text-encoder-fast-stream",
                # same output (md5 of the WAV unchanged, with and without a voice, 4-bit and BF16), one call per op
                # instead of one per head or per term
                "--lora-fused-swiglu", "--lora-fused-residual", "--adaln-affine-metal", "--sdpa-serial-heads", "0"]
        for path in plan["voices"]:
            cmd += ["--ref-audio", str(Path(path).resolve())]
        return cmd + later_switches(cmd, plan)
    if plan.get("task") == "Ref2VA":
        cmd[cmd.index("--transformer") + 1] = str(ref_dit())
        cmd[cmd.index("--turbo-lora") + 1] = str(ref_turbo_video())
        cmd += ["--vision-encoder", str(fl2va / "text_encoder"), "--ref-image-size", REF_IMAGE_SIZE]
        for path in plan["ref_images"]:
            cmd += ["--ref-image", str(Path(path).resolve())]
        for path in plan.get("ref_videos", ()):
            cmd += ["--ref-video", str(Path(path).resolve())]
        if plan.get("ref_videos"):
            cmd += ["--ref-video-size", REF_VIDEO_SIZE]
        for path in plan["ref_audios"]:
            cmd += ["--ref-audio", str(Path(path).resolve())]
        if plan.get("drive"):  # the same recording, locked into the clip's own audio
            cmd += ["--drive-audio", str(Path(plan["drive"]).resolve())]
            # same mp4 (md5) as without them: 511 -> 462 s on M6 24 GB at 480x864 (text only), 474 -> 417 s with a
            # picture; then the fast path's video VAE decode (PSNR 44.5 dB against the exact decode): 397 s
            cmd += sized(DRIVE_SAME_OUTPUT, plan) + DRIVE_FAST_VAE
            cmd += ["--adaln-disk-cache", str(CACHE / "adaln"), "--video-vae-param-cache", str(CACHE / "vae-param")]
            import h3mac_audio as A
            w8 = A.ref_w8a8_on(sys.modules[__name__])
            keep_w8a8 = w8 and fast_parts_on()
            if ((total_memory_gb() or 0) >= DRIVE_RESIDENT["min_total_gb"]
                    and (keep_w8a8 or plan["width"] * plan["height"] <= DRIVE_RESIDENT["max_pixels"])):
                keep_blocks(cmd, A.REF_W8A8_RESIDENT if w8 else DRIVE_RESIDENT)
                if keep_w8a8:
                    cmd += ref_attention(plan)
        elif fast_parts_on():
            cmd += sized(DRIVE_SAME_OUTPUT, plan) + (DRIVE_FAST_VAE if plan.get("int8") else INT8_DECODE)
            cmd += ["--video-vae-param-cache", str(CACHE / "vae-param")]
            if keeps_ref_blocks():
                import h3mac_audio as A
                keep_blocks(cmd, A.REF_W8A8_RESIDENT)
                cmd += ref_attention(plan)
        if plan.get("hold_tail"):
            cmd += ["--hold-tail", str(Path(plan["hold_tail"]).resolve())]
        elif plan.get("tail"):
            cmd += ["--context-video", str(Path(plan["tail"]).resolve()), "--context-frames", str(EXTEND_FRAMES),
                    "--context-audio-frames", str(EXTEND_AUDIO_FRAMES)]
            if fast_parts_on() and engine_knows(MATCH_TONE):
                cmd += MATCH_TONE
            if fast_parts_on() and engine_knows(EXTEND_SHARPEN[:1]):
                cmd += EXTEND_SHARPEN
        if "--adaln-disk-cache" not in cmd:
            # Ref2VA clips use two tables (pictures only; with reference sound: voice, video with sound, extend),
            # both built by warm-cache; from disk the same bits (engine mp4 md5 equal, built / loaded), 0.0 s
            # instead of 2.1 s (M5 Ultra) / 5.5 s (M6)
            cmd += ["--adaln-disk-cache", str(CACHE / "adaln")]
        if not plan.get("drive") and not plan.get("extend_src"):
            cmd += own_sound_loudness()
        import h3mac_audio as A
        if A.ref_w8a8_on(sys.modules[__name__]):  # the store is built and H3MAC_REF_W8A8 is not 0
            cmd += A.w8a8_args(sys.modules[__name__])
        return cmd + later_switches(cmd, plan) + encoder_switches(plan)
    if plan.get("int8"):
        cmd += ["--w8a8-weights", str(text_store()), "--fc2-split-k", "4", *sized(fast_switches(small_canvas(plan)), plan)]
    elif fast_parts_on():
        cmd += sized(DRIVE_SAME_OUTPUT, plan) + INT8_DECODE + ["--adaln-disk-cache", str(CACHE / "adaln"),
                                                               "--video-vae-param-cache", str(CACHE / "vae-param")]
    if set_dir("transformer"):
        import h3mac_audio as A
        if "--w8a8-weights" not in cmd:
            cmd += A.w8a8_args(sys.modules[__name__])
        if not plan.get("small_start") and keeps_ref_blocks():
            # as for reference clips. A text clip of 8 forwards, 480x864, 5 s, on a set's DiT, M5 Ultra 256 GB, one run each: 25.0 -> 22.8 s a step,
            # together with --sdpa-serial-heads 0 (which that Mac gets here either way): how much is from the kept blocks was not measured
            keep_blocks(cmd, A.REF_W8A8_RESIDENT)
    if plan.get("small_start"):
        w, h, n = plan["small_start"]
        cmd += ["--draft-resolution", f"{w}x{h}", "--draft-steps", str(n), *SMALL_START]
    if plan.get("picture_turbo"):
        cmd[cmd.index("--turbo-lora") + 1] = str(MODELS / PICTURE_TURBO)
        cmd += PICTURE_SWITCHES[:-1] + [FROM_CLIP_SHARPEN if plan["from_clip"] else PICTURE_SWITCHES[-1]]
        if plan["picture_prompt"]:
            cmd += [*fast_sound(), PICTURE_PROMPT, plan["picture_prompt"]]
    cmd += own_sound_loudness()
    return cmd + later_switches(cmd, plan) + encoder_switches(plan)


def forwards(plan):
    """The clip's forwards, for the line that announces it."""
    own = f"{plan['steps'] - 1} 次 DiT"
    if plan.get("small_start"):
        own += "（前 {2} 次 {0}x{1}）".format(*plan["small_start"])
    first = plan.get("picture_prompt") or plan.get("fast_path") and not plan.get("quick") and engine_knows([SOUND_FIRST])
    return f"聲音 {SOUND_STEPS} 次短的＋畫面 {own}" if first else own


def spec_summary(m, plans, profile):
    vids = [(j, plans[j["id"]]) for j in m["jobs"] if j["type"] == "video"]
    run = [(j, p) for j, p in vids if "skip" not in p]
    lines = [(j, plans[j["id"]]) for j in m["jobs"] if j["type"] == "tts" and "skip" not in plans[j["id"]]]
    imgs = [plans[j["id"]] for j in m["jobs"] if j["type"] == "image" and "skip" not in plans[j["id"]]]
    skipped = [j["id"] for j in m["jobs"] if "skip" in plans[j["id"]]]
    secs = sum(p["seconds"] for _, p in run)
    sizes = sorted({f"{p['width']}x{p['height']}" for _, p in run})
    est = sum(p["estimate_s"] for _, p in run + lines) + sum(p["estimate_s"] for p in imgs)
    sets = sorted({p["model"] for p in plans.values() if p.get("model")})
    line = (f"Mac（{profile}{'、模型組 ' + '／'.join(sets) if sets else ''}）：影片 {len(run)} 支（共 {secs:g} 秒，畫面 {'/'.join(sizes) or '-'}）"
            + (f"、配音 {len(lines)} 句（共 {sum(p['seconds'] for _, p in lines):g} 秒）" if lines else ""))
    if imgs:
        canvases = "/".join(sorted({f"{p['width']}x{p['height']}" for p in imgs}))
        line += f"、圖 {len(imgs)} 張（{canvases}）"
    line += f"，估計約 {fmt_estimate(est)}" + ("" if estimate_measured() else f"（照 24 GB 的 M6 算，{chip_name() or '這顆晶片'} 沒有量過）")
    if skipped:
        line += f"；這台 Mac 不做、會標成 skipped：{', '.join(skipped)}"
    return line


# ---------------------------------------------------------------- media checks
def media_check(path):
    """Full decode of video and audio, plus the streams and the audio level. Returns (info, error)."""
    ff = ffmpeg_exe()
    p = subprocess.run([ff, "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True)
    if p.returncode != 0 or p.stderr.strip():
        return {}, f"ffmpeg 解碼失敗：{(p.stderr or '').strip()[:400]}"
    head = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    info = {"decode_check": "ok"}
    v = re.search(r"Video: (\w+).*?, (\d+)x(\d+)", head)
    a = re.search(r"Audio: (\w+).*?(\d+) Hz, (\w+)", head)
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", head)
    if v:
        info["video"] = f"{v.group(1)} {v.group(2)}x{v.group(3)}"
    if d:
        info["duration"] = round(int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)), 3)
    if not a:
        return info, "成品沒有聲音軌"
    info["audio"] = f"{a.group(1)} {a.group(2)} Hz {a.group(3)}"
    vol = subprocess.run([ff, "-hide_banner", "-i", str(path), "-map", "0:a", "-af", "volumedetect", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    m = re.search(r"mean_volume: (-?[\d.]+) dB", vol)
    if m:
        info["audio_mean_db"] = float(m.group(1))
    return info, None


def keyframe_match(video, image, n, width, height):
    """PSNR / SSIM of frame n against the keyframe (stretched to the canvas, as the engine does)."""
    ff = ffmpeg_exe()
    graph = (f"[0:v]select=eq(n\\,{n}),format=rgb24[a];[1:v]scale={width}:{height},format=rgb24[b];[a][b]")
    out = {}
    for metric, pat in (("psnr", r"average:([\d.]+|inf)"), ("ssim", r"All:([\d.]+)")):
        err = subprocess.run([ff, "-hide_banner", "-i", str(video), "-i", str(image), "-lavfi", graph + metric,
                              "-frames:v", "1", "-f", "null", "-"], capture_output=True, text=True).stderr
        m = re.search(pat, err)
        if not m:
            return None
        out[metric] = m.group(1)
    return {"frame": n, "psnr_db": round(float(out["psnr"]), 2), "ssim": round(float(out["ssim"]), 3)}


# ---------------------------------------------------------------- files only setup reads
def te4_ready():
    """The 4-bit text encoder is finished (its quant_config.json is written last), with every shard and all of their bytes."""
    folder = MODELS / TE4
    try:
        index = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf-8"))
        sizes = [(folder / shard).stat().st_size for shard in set(index["weight_map"].values())]
        return (folder / "quant_config.json").is_file() and bool(sizes) and sum(sizes) >= index["metadata"]["total_size"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def spare_shards():
    """Shards of the BF16 text encoder (13 of 14, 63 GB) that nothing reads any more once the 4-bit build is here: clips take
    the language layers from that build and only the vision tower from the BF16 files. [] while one of them may be needed."""
    if KEYFRAME_TE == "bf16" or not te4_ready():
        return []
    try:
        names = json.loads((BF16_TE / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        seen = {shard for key, shard in names.items() if key.startswith("model.visual.")}
        return sorted(set(names.values()) - seen) if seen else []
    except (OSError, ValueError, KeyError, AttributeError):
        return []


def elsewhere(path):
    """It is a link, or below one, to something outside this install."""
    return MODELS.resolve() not in path.resolve().parents


def slim(args):
    """Delete what spare_shards() names. Without --yes it only says what would go. -> exit code"""
    files = [f for f in (BF16_TE / s for s in spare_shards()) if f.is_file()]
    if not files:
        say("✅ 沒有可以省的檔案" if spare_shards() else "這個安裝還不能省空間：先跑完 `sh h3mac.sh setup`（要有完整的 4-bit 文字編碼器）")
        return 0
    if any(map(elsewhere, files)):
        say(f"⚠️ {BF16_TE} 連到這個安裝以外的地方，別的程式可能還要用：不刪")
        return 1
    gb = sum(f.stat().st_size for f in files) / 1e9
    say(f"文字編碼器原檔裡有 {len(files)} 個檔案（{gb:.0f} GB）只有 setup 轉 4-bit 時才讀，現在沒有東西會用到：\n   {BF16_TE}")
    if not args.yes:
        say("還沒刪。要騰出這些空間：`sh h3mac.sh slim --yes`（以後要用可以再從 Hugging Face 下載）")
        return 0
    for f in files:
        f.unlink()
    say(f"✅ 騰出 {gb:.0f} GB。成品不變，重跑 setup 也不會再下載它們")
    return 0


# ---------------------------------------------------------------- check
def check(args=None, quiet=False):
    ok = True
    out = []
    if sys.platform != "darwin" or os.uname().machine != "arm64":
        out.append("❌ 這不是 Apple Silicon Mac：Mac 版只在 M 系列晶片上跑")
        ok = False
    if not PY.is_file():
        out.append(f"❌ 引擎還沒裝：{ENGINE}")
        ok = False
    else:
        info = subprocess.run([str(PY), "-I", "-c", "import json, mlx.core as mx; d = mx.device_info(); "
                               "print(json.dumps([mx.__version__, d.get('device_name'), d.get('memory_size'), "
                               "d.get('max_recommended_working_set_size')]))"],
                              capture_output=True, text=True, timeout=120)
        try:
            ver, dev, mem, wset = json.loads(info.stdout.strip().splitlines()[-1])
            out.append(f"✅ MLX {ver}　{dev}　記憶體 {mem / 2**30:.0f} GB（MLX 建議上限 {wset / 1e9:.1f} GB）")
        except (ValueError, IndexError, TypeError):
            out.append(f"❌ 引擎的 Python 起不來：{(info.stderr or '')[-400:]}")
            ok = False
        have = installed_version(ENGINE)
        manifest = read_manifest(ENGINE_MANIFEST)
        bad = tree_mismatches(ENGINE, manifest)
        if have != ENGINE_COMMIT or bad:
            out.append(f"❌ 引擎檔案和這個 skill 要的 {ENGINE_COMMIT[:12]} 不一樣（VERSION {str(have)[:12]}，"
                       f"{len(bad)} 個檔案 sha256 不符{'：' + ', '.join(bad[:3]) if bad else ''}）：跑 setup")
            ok = False
        else:
            out.append(f"✅ 引擎 minimax-h3-mac {ENGINE_COMMIT[:12]}（上游 {ENGINE_BASE[:7]}＋"
                       f"{len(list(PATCHES.glob('*.patch')))} 個補丁，{len(manifest)} 個檔案 sha256 相符）")
    skill_v = installed_version(SKILL)
    if skill_v and (SKILL / "MANIFEST.sha256").is_file():
        bad = tree_mismatches(SKILL, read_manifest(SKILL / "MANIFEST.sha256"))
        out.append(f"✅ skill {skill_v[:12]}（檔案 sha256 相符）" if not bad else
                   f"⚠️ skill 檔案和 VERSION {skill_v[:12]} 對不上：{', '.join(bad[:4])}")
    for folder, repo, rev, _, need in ASSETS:
        miss = [f for f in need if not (MODELS / folder / f).is_file()]
        if not miss:
            idx = [MODELS / folder / f for f in need if f.endswith(".safetensors.index.json")]
            for ix in idx:  # every shard the index points at
                shards = set(json.loads(ix.read_text(encoding="utf-8"))["weight_map"].values())
                if ix.parent == BF16_TE:
                    shards -= set(spare_shards())
                miss += [str(Path(ix.parent.name) / s) for s in shards if not (ix.parent / s).is_file()]
        if miss:
            out.append(f"❌ 少模型 {repo}@{rev[:7]}：{', '.join(miss[:4])}")
            ok = False
    if not te4_ready():
        out.append(f"❌ {'4-bit 文字編碼器不完整' if (MODELS / TE4 / 'quant_config.json').is_file() else '還沒做 4-bit 文字編碼器'}：{MODELS / TE4}")
        ok = False
    if ok:
        out.append(f"✅ 模型齊全：{MODELS}")
    # optional: without them clips run without the fast path and pictures (LoRA route) are skipped
    lacking = [n for n, gone in (("pDMD LoRA", not (MODELS / FAST_LORA).is_file()), ("W8A8 區塊", fast_w8a8_missing())) if gone]
    out.append("✅ 快速路徑的兩份權重也裝好了" if not lacking else
               f"⚠️ 快速路徑少 {'、'.join(lacking)}：片段照舊跑（較慢）；跑 setup 會準備（約 21 GB）")
    if picture_turbo_wanted():
        out.append("✅ 照片開頭（沒有尾格）、5.5 秒以內的片段用三步的 FL2V Turbo v1.3" if adapter_ready(MODELS / PICTURE_TURBO) else
                   "⚠️ 照片開頭（沒有尾格）、5.5 秒以內的片段用的 FL2V Turbo v1.3 還沒轉好：先用 Turbo v4 四步，慢約三成；跑 setup 會下載並轉好")
    elif adapter_ready(MODELS / PICTURE_TURBO) and not engine_knows([PICTURE_PROMPT]):
        out.append("⚠️ 引擎太舊，不認得 --picture-prompt：從圖片開始的片段都走四步，台詞可能燒成字幕；跑 setup 更新引擎")
    # optional: without them ref / extend jobs are skipped, text and frames still run
    out.append("✅ 參考生成（Ref2VA DiT＋Ref2V Turbo）也裝好了：ref／extend、配音（tts）、鎖音（drive_audio）可以做"
               if ref_ready() else
               "⚠️ 參考生成的權重沒有裝好：ref／extend、配音、鎖音工作會跳過（setup 會補齊；整套約 70 GB）")
    if ref_ready():
        v1 = adapter_ready(REF_TURBO_VIDEO) or ref_turbo_wanted() == "0.1"
        out.append("⚠️ 參考生成的片段用的 Ref2V Turbo v1.0 768p 還沒轉好：ref／extend／鎖音先用 v0.1，主角可能滑出畫面；跑 setup 會下載並轉好"
                   if not v1 else f"✅ 參考生成的片段用 {ref_turbo_video().name}")
        if ref_turbo_wanted() not in ("", "0.1", "1.0"):
            out.append(f"⚠️ 不認得 H3MAC_REF_TURBO={os.environ['H3MAC_REF_TURBO']}（可以用 v0.1 或 v1.0）：當成沒有設")
        out.append("✅ 配音用的 4-bit Ref2VA 也轉好了" if tts_q4_ready() else
                   "⚠️ 配音用的 4-bit Ref2VA 還沒轉：配音照做，用 BF16 的 DiT（約慢 2.5 倍）；跑 setup 會轉（不到一分鐘）")
    probe_cc = subprocess.run([str(PY), "-I", "-c", "import opencc"], capture_output=True) if PY.is_file() else None
    if probe_cc is not None and probe_cc.returncode != 0:
        out.append("⚠️ 引擎的 Python 沒有 OpenCC：配音的中文台詞不會先轉簡體（跑 setup）")
    # a job that names no model draws on the default set; one that is not whole gets its own ❌ line below
    default = default_model()
    with using_model(M.OFFICIAL if default != M.OFFICIAL and M.read_set(MODELS, default)["problems"] else default):
        dit = M.title(set_dir("transformer")) if image_on_set() else None
        out.append((f"✅ 生圖（{dit}＋P-Image-OSS 的 LoRA、文字編碼器、圖片 VAE）也裝好了" if dit else
                    "✅ 生圖（P-Image-OSS：合併好的 W8A8 store＋文字編碼器＋圖片 VAE）也裝好了" if image_merged_ready() else
                    "✅ 生圖（P-Image-OSS：LoRA＋文字編碼器＋圖片 VAE）也裝好了") if image_ready() else
                   "⚠️ 裝好的引擎還沒有生圖：image 工作會跳過（換成含生圖的引擎版本後再跑 setup）" if not image_engine_ready() else
                   f"⚠️ 生圖的權重不齊（{dit} 畫圖要有 P-Image-OSS 的 LoRA）：image 工作會跳過，跑 setup 會補齊" if dit else
                   "⚠️ 沒有生圖的權重：image 工作會跳過（setup 會下載約 17 GB）")
    for name in installed_sets()[1:]:
        s, own = M.read_set(MODELS, name), name == default_model()
        out.append(f"{'❌' if own else '⚠️'} {not_whole(s, job=False)}" if s["problems"] else
                   f"✅ 模型組 {name}（{s['title']}）：{'、'.join(M.PARTS[p] for p in s['parts'])}")
        if own:
            out.append(f"   這個安裝預設用 {name}（H3MAC_MODEL）；工作裡寫了 model 的照工作的")
            ok = ok and (quiet or not s["problems"])   # run asks quietly, after it has looked at the set of every job
    ff = ffmpeg_exe()
    enc = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout if ff else ""
    if not ff or "libx264" not in enc or " aac " not in enc:
        out.append("❌ 沒有可用的 ffmpeg（要有 libx264 與 aac）：跑 setup")
        ok = False
    else:
        out.append(f"✅ ffmpeg：{ff}")
    free, total, swap = free_memory_gb(), total_memory_gb(), swap_used_gb()
    disk = shutil.disk_usage(HOME if HOME.exists() else Path.home()).free / 1e9
    mem_line = f"記憶體可用約 {free:.1f}/{total:.0f} GB" if free and total else "記憶體：讀不到"
    if swap:
        mem_line += f"，swap 已用 {swap:.1f} GB"
    if total and total < 23:
        out.append(f"❌ {mem_line}：至少要 24 GB 統一記憶體")
        ok = False
    elif free is not None and free < 12:
        out.append(f"⚠️ {mem_line}：生成時記憶體峰值 480P 約 10 GB、720P 5 秒約 12 GB、10 秒約 19 GB，先關掉吃記憶體的程式（瀏覽器、其他模型）")
    else:
        out.append(f"✅ {mem_line}")
    spare = sum(f.stat().st_size for f in (BF16_TE / s for s in spare_shards()) if f.is_file() and not elsewhere(f)) / 1e9
    out.append(("✅" if disk > 5 else "⚠️") + f" 硬碟剩 {disk:.0f} GB" + ("" if disk > 5 else "（成品要空間）")
               + (f"；`sh h3mac.sh slim` 可以再騰出 {spare:.0f} GB（只有安裝時才讀的檔案）" if spare > 1 else ""))
    if not quiet:
        for line in out:
            say(line)
        say("✅ 可以開始生成" if ok else "→ 執行 `sh h3mac.sh setup`，做完再 check 一次")
    return ok


# ---------------------------------------------------------------- setup
def sh(cmd, **kw):
    say("   $ " + " ".join(str(c) for c in cmd[:6]) + (" …" if len(cmd) > 6 else ""))
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def install_engine():
    """Upstream tarball at the pinned commit (no git needed) + the fork's patches = the fork commit, checked file by
    file against mac/engine-manifest.sha256, then VERSION. uv sync --frozen comes after."""
    manifest = read_manifest(ENGINE_MANIFEST)
    if installed_version(ENGINE) == ENGINE_COMMIT and PY.is_file() and not tree_mismatches(ENGINE, manifest):
        say(f"   引擎已是 {ENGINE_COMMIT[:12]}（{len(manifest)} 個檔案 sha256 相符）")
        return
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="engine-", dir=HOME))
    url = f"https://codeload.github.com/{ENGINE_REPO}/tar.gz/{ENGINE_BASE}"
    say(f"   下載引擎 {url}")
    tgz = tmp / "engine.tar.gz"
    with urllib.request.urlopen(url, timeout=120) as r, open(tgz, "wb") as f:
        shutil.copyfileobj(r, f)
    digest = hashlib.sha256(tgz.read_bytes()).hexdigest()
    if digest != ENGINE_TARBALL_SHA256:
        sys.exit(f"❌ 引擎壓縮檔的 sha256 不對（{digest}），停止")
    with tarfile.open(tgz) as t:
        t.extractall(tmp, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(tmp)
    src = tmp / f"minimax-h3-mac-{ENGINE_BASE}"
    for p in sorted(PATCHES.glob("*.patch")):
        say(f"   補丁 {p.name}")
        sh(["patch", "-p1", "-s", "-N", "-d", src, "-i", p])
    bad = tree_mismatches(src, manifest)
    if bad:
        sys.exit(f"❌ 補上補丁後有 {len(bad)} 個檔案和 {ENGINE_COMMIT[:12]} 對不上（{', '.join(bad[:4])}），停止")
    (src / "VERSION").write_text(ENGINE_COMMIT + "\n", encoding="utf-8")
    keep_venv = ENGINE / ".venv"
    if keep_venv.is_dir():  # uv sync --frozen makes it match the (maybe new) lock; no need to rebuild it
        keep_venv.rename(src / ".venv")
    if ENGINE.exists():
        shutil.rmtree(ENGINE)
    src.rename(ENGINE)
    shutil.rmtree(tmp, ignore_errors=True)
    say(f"   引擎 {ENGINE_COMMIT[:12]}：{len(manifest)} 個檔案 sha256 相符")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hf_download_cmd(asset):
    """`hf download` of one pinned asset. One --include flag per pattern: with `--include a b`, b becomes a
    positional file name and a is silently dropped (FL2VA/model_index.json went missing that way)."""
    folder, repo, rev, include, _ = asset
    gone = [s for s in spare_shards() if not (BF16_TE / s).is_file()] if folder == "MiniMax-H3" else []   # after `slim`
    return ([ENGINE / ".venv" / "bin" / "hf", "download", repo, "--revision", rev, "--local-dir", MODELS / folder,
             "--max-workers", "8"] + [a for pat in include or [] for a in ("--include", pat)]
            + [a for s in gone for a in ("--exclude", f"FL2VA/text_encoder/{s}")])


def setup(args):
    uv = uv_exe()
    if not uv:
        sys.exit("❌ 找不到 uv：用 `sh h3mac.sh setup` 啟動（它會先裝 uv）")
    if sys.platform != "darwin" or os.uname().machine != "arm64":
        sys.exit("❌ Mac 版只在 Apple Silicon 上跑")
    say("⓪ 模型授權（下載任何權重之前）")
    licence(accept=getattr(args, "accept_license", False), ask=True)
    say(f"① 引擎 → {ENGINE}")
    install_engine()
    sh([uv, "sync", "--frozen", "--python", "3.12", "--project", ENGINE])
    say(f"② ffmpeg → {FFMPEG}")
    if not FFMPEG.exists():
        sh([uv, "venv", "--quiet", "--python", "3.12", TOOLS])
        sh([uv, "pip", "install", "--quiet", "--python", TOOLS / "bin" / "python", FFMPEG_PKG])
        exe = subprocess.run([str(TOOLS / "bin" / "python"), "-I", "-c",
                              "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                             capture_output=True, text=True, check=True).stdout.strip()
        FFMPEG.parent.mkdir(parents=True, exist_ok=True)
        FFMPEG.symlink_to(exe)
    say(f"③ 模型 → {MODELS}（第一次約 117 GB，參考生成另外約 70 GB）")
    env = dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1")  # plain HTTP was ~3x faster than Xet here
    for asset in ASSETS:
        repo, cmd = asset[1], hf_download_cmd(asset)
        for attempt in (1, 2):
            try:
                sh(cmd, env=env)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    sys.exit(f"❌ {repo} 下載失敗兩次，停止（再跑一次 setup 會接著下載）")
                say("   下載中斷，再試一次")
    say(f"④ 4-bit 文字編碼器 → {MODELS / TE4}")
    if te4_ready():
        say("   已經有了")
    else:
        (MODELS / TE4 / "quant_config.json").unlink(missing_ok=True)
        sh([PY, ENGINE / "scripts" / "quantize_text_encoder.py", "--source", MODELS / "MiniMax-H3" / "FL2VA" / "text_encoder",
            "--output", MODELS / TE4, "--bits", "4", "--group-size", "64", "--num-layers", "50"])
    say(f"⑤ 快速路徑與生圖要的兩份權重：pDMD LoRA（1.4 GB）、FL2VA 的 W8A8 區塊（19 GB，在這台轉換）→ {MODELS}")
    build_fast_weights(env)
    say(f"⑥ 參考生成：Ref2VA DiT（約 66 GB）；參考片段、配音和照片開頭用的三份 Turbo LoRA（各約 2 GB，在這台轉換）→ {MODELS}")
    for asset in REF_ASSETS:
        for attempt in (1, 2):
            try:
                sh(hf_download_cmd(asset), env=env)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    sys.exit(f"❌ {asset[1]} 下載失敗兩次，停止（再跑一次 setup 會接著下載）")
                say("   下載中斷，再試一次")
    for adapter, source, off in ((REF_TURBO, REF_TURBO_SOURCE, None),
                                 (REF_TURBO_VIDEO, REF_TURBO_VIDEO_SOURCE, ref_turbo_wanted() == "0.1" and "H3MAC_REF_TURBO=v0.1"),
                                 (MODELS / PICTURE_TURBO, PICTURE_TURBO_SOURCE, picture_turbo_off())):
        if off:
            say(f"   {adapter.name} 不準備：設了 {off}")
            continue
        if adapter_ready(adapter, hashes=True):
            say(f"   {adapter.name} 已經轉好了（每個檔案都核對過）")
            continue
        # The converter refuses a folder with files in it, so it writes beside the final place: a setup that is stopped
        # here, or a copy with missing files, starts over next time.
        fresh = adapter.with_name(adapter.name + ".tmp")
        try:
            remove_tree(fresh)
            src_dir = MODELS / "comfy-loras"
            src = src_dir / source["file"]
            sh([ENGINE / ".venv" / "bin" / "hf", "download", source["repo"], source["file"],
                "--revision", source["revision"], "--local-dir", src_dir], env=env)
            digest = hashlib.sha256()
            with open(src, "rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != source["sha256"]:
                src.unlink()  # the next setup downloads it again
                sys.exit(f"❌ {src.name} 的 sha256 不對，已刪掉")
            sh([PY, ENGINE / "scripts" / "convert_comfy_lora_to_mlx.py", "--source", src,
                "--config", REF_TRANSFORMER / "config.json", "--output-dir", fresh,
                "--source-repo", source["repo"], "--source-revision", source["revision"]])
            remove_tree(adapter)
            os.replace(fresh, adapter)
        except (subprocess.CalledProcessError, SystemExit, OSError) as e:
            why = "下載或轉換失敗，原因在上面" if isinstance(e, subprocess.CalledProcessError) else getattr(e, "strerror", None) or str(e).removeprefix("❌ ")
            if adapter == REF_TURBO:
                sys.exit(f"❌ 參考片段和配音要用的 {adapter.name} 沒有裝好（{why}）：再跑一次 setup 會接著做")
            instead = "參考生成先用 v0.1" if adapter == REF_TURBO_VIDEO else "照片開頭的片段先用 Turbo v4，四步"
            say(f"   ⚠️ {adapter.name} 沒有裝好（{why}）：{instead}；再跑一次 setup 會重新轉")
        finally:
            remove_tree(fresh)
    say(f"⑦ 配音用的 4-bit Ref2VA → {TTS_Q4}")
    build_tts_q4()
    import h3mac_audio
    say(f"⑧ Ref2VA 的 W8A8 區塊（ref／extend／鎖音用）→ {h3mac_audio.ref_w8a8_dir(sys.modules[__name__])}")
    h3mac_audio.build_ref_w8a8(sys.modules[__name__])
    if not image_engine_ready():
        say("⑨ 生圖：這版引擎還沒有生圖路徑，略過（skill 釘住含生圖的引擎後再跑一次 setup）")
        say("✅ setup 完成")
        check()
        return
    say(f"⑨ 生圖：P-Image-OSS 文字編碼器、圖片 VAE（約 15 GB）與 LoRA → {MODELS}")
    for asset in IMAGE_ASSETS:
        for attempt in (1, 2):
            try:
                sh(hf_download_cmd(asset), env=env)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    sys.exit(f"❌ {asset[1]} 下載失敗兩次，停止（再跑一次 setup 會接著下載）")
                say("   下載中斷，再試一次")
    if image_merged_ready() and args.model in (None, M.OFFICIAL) and not M.names(MODELS):  # a model set draws with the LoRA
        say(f"   合併好的 W8A8 store（{IMAGE_MERGED.name}）核對過了：不用 LoRA")
    elif IMAGE_LORA.is_file() and sha256_file(IMAGE_LORA) == IMAGE_LORA_SHA256:
        say("   P-Image-OSS LoRA 已經轉好了")
    else:
        src_dir = MODELS / "P-Image-OSS-Comfy"
        src = src_dir / IMAGE_LORA_SOURCE["file"]
        sh([ENGINE / ".venv" / "bin" / "hf", "download", IMAGE_LORA_SOURCE["repo"], IMAGE_LORA_SOURCE["file"],
            "--revision", IMAGE_LORA_SOURCE["revision"], "--local-dir", src_dir], env=env)
        if sha256_file(src) != IMAGE_LORA_SOURCE["sha256"]:
            sys.exit(f"❌ {src.name} 的 sha256 不對，停止")
        sh([PY, ENGINE / "scripts" / "convert_p_image_lora.py", "--source", src,
            "--config", MODELS / "MiniMax-H3-MLX-Argus-Calibrated-INT8" / "config.json", "--output", IMAGE_LORA,
            "--source-repo", IMAGE_LORA_SOURCE["repo"], "--source-revision", IMAGE_LORA_SOURCE["revision"]])
        if sha256_file(IMAGE_LORA) != IMAGE_LORA_SHA256:
            sys.exit(f"❌ 轉好的 {IMAGE_LORA.name} sha256 和釘住的不一樣，停止")
    say("✅ setup 完成")
    check()


def add_model_set(name):
    """setup --model: the engine's own script downloads, checks and converts what this set still lacks. Without it (an engine from
    before it), and after an error, everything else works as before."""
    script = ENGINE / "scripts" / "convert_community_model.py"
    say(f"⑩ 模型組 {name} → {MODELS / M.FOLDER / name}")
    if not script.is_file():
        say("   ⚠️ 裝好的引擎還沒有 scripts/convert_community_model.py：更新 skill 後再跑一次")
        return False
    try:
        sh([PY, script, name, "--models", MODELS])
    except subprocess.CalledProcessError:
        say("   ⚠️ 沒有做好（原因在上面）：官方模型照常可用；再跑一次會接著做還沒有的部分")
        return False
    problems = M.read_set(MODELS, name)["problems"]
    say(f"   ⚠️ {'；'.join(problems)}" if problems else
        f"   ✅ 可以用了：工作或 manifest 最外層寫 \"model\": \"{name}\"，或整個安裝設 H3MAC_MODEL={name}")
    return not problems


def existing_install():
    """Weights or stores from an earlier setup are here (an install from before the licence step): the licence step
    prints the terms and records "existing-install" instead of stopping it. Only real weight files count: FL2VA
    safetensors, the INT8 store, the 4-bit text encoder. Folders and small files do not, because the licence step
    itself writes models/MiniMax-H3/LICENSE before anyone accepted."""
    def weights(folder, pattern="*.safetensors"):
        return any(p.is_file() and p.stat().st_size > 0 for p in (MODELS / folder).glob(pattern))
    return (weights("MiniMax-H3/FL2VA", "**/*.safetensors")
            or ((MODELS / ASSETS[1][0] / "quant_config.json").is_file() and weights(ASSETS[1][0]))
            or ((MODELS / TE4 / "quant_config.json").is_file() and weights(TE4)))


def licence(accept=False, ask=False):
    """The model licence step (h3license.ensure): setup's first step, and the first step of the weight builders that
    can also run on their own (build_fast_weights, build_tts_q4, h3mac_audio.build_ref_w8a8). One record per user,
    shared with the engine's own check."""
    return h3license.ensure(license_path=LICENSE_TEXT, accept=accept, existing=existing_install(), ask=ask, say=say,
                            by="h3-colab-skill h3mac.py")


def fast_w8a8_missing(root=None):
    """The files the W8A8 store of the FL2VA DiT still lacks (names only; build_fast_weights checks the hashes)."""
    root = root or MODELS / FAST_W8A8
    return [f for f in ("w8a8_manifest.json", *read_manifest(FAST_W8A8_MANIFEST)) if not (root / f).is_file()]


def converted_hashes(root, names):
    """{file: sha256} of the store in root as its converter recorded it; a file it does not list never matches."""
    try:
        blocks = json.loads((root / "w8a8_manifest.json").read_text(encoding="utf-8"))["blocks"].values()
        wrote = {b["file"]: b["sha256"] for b in blocks}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        wrote = {}
    return {name: wrote.get(name) for name in names}


def build_fast_weights(env=None):
    """The two weights of the fast path; pictures (P-Image-OSS LoRA route) and 480P clips use the W8A8 store too.
    Neither stops setup: without them clips run as before and pictures are skipped, and setup can be run again.
    The store is converted into a .part folder and gets its name only when it is whole, so a stopped conversion is
    never taken for a store. Its blocks have the hashes of the list on an M6 and an M5 Ultra; another chip may round a
    few values differently, so a store that differs from the list but is as the converter wrote it is kept, with a
    warning."""
    lora, store, missing = MODELS / FAST_LORA, MODELS / FAST_W8A8, fast_w8a8_missing()
    if missing or not lora.is_file():
        licence()
    if lora.is_file():
        say("   pDMD LoRA 已經有了")
    else:
        for attempt in (1, 2):
            try:
                sh(hf_download_cmd(FAST_LORA_ASSET), env=env)
                break
            except subprocess.CalledProcessError:
                say("   下載中斷，再試一次" if attempt == 1 else
                    "   ⚠️ pDMD LoRA 下載失敗兩次：preview 先照舊跑 4 步；再跑一次 setup 會接著下載")
        if lora.is_file() and sha256_file(lora) != FAST_LORA_SHA256:
            lora.unlink()
            say("   ⚠️ pDMD LoRA 的 sha256 不對，已刪掉：preview 先照舊跑 4 步")
    if not missing:
        say("   W8A8 區塊已經有了")
        return
    if store.exists():
        say(f"   {store.name} 少 {len(missing)} 個檔案（{', '.join(missing[:3])}），重新轉換")
    part = store.with_name(store.name + ".part")
    remove_tree(part)
    free = shutil.disk_usage(MODELS).free / 1e9
    ahead = 0 if ref_dit_ready() else REF_DOWNLOAD_GB  # setup's next step
    if free < FAST_W8A8_GB + 5 + ahead:
        say(f"   ⚠️ 硬碟剩 {free:.0f} GB，轉換要 {FAST_W8A8_GB + 5} GB"
            + (f"、後面的參考生成還要下載 {ahead} GB" if ahead else "") + "：這次跳過，騰出空間後再跑一次 setup")
        return
    try:
        sh([PY, ENGINE / "scripts" / "convert_int8_w8a8.py", "--transformer", MODELS / ASSETS[1][0], "--out", part])
    except subprocess.CalledProcessError:
        remove_tree(part)
        say("   ⚠️ W8A8 轉換失敗（原因在上面）：片段照舊跑，生圖會跳過；再跑一次 setup 會重做")
        return
    manifest = read_manifest(FAST_W8A8_MANIFEST)
    bad = tree_mismatches(part, manifest)
    if bad and (fast_w8a8_missing(part) or tree_mismatches(part, converted_hashes(part, manifest))):
        remove_tree(part)
        say(f"   ⚠️ 轉出來的 W8A8 檔案不完整或壞了（{', '.join(bad[:3])}），已刪掉：片段照舊跑，生圖會跳過；再跑一次 setup 會重做")
        return
    remove_tree(store)
    part.rename(store)
    say(f"   {len(manifest)} 個區塊檔 sha256 相符" if not bad else
        f"   ⚠️ {len(bad)} 個區塊檔和 {FAST_W8A8_MANIFEST.name} 的 sha256 不同，檔案本身完整，照樣使用："
        "核對表是在 M6 和 M5 Ultra 上做的，其他晶片算出來可能差一點，那種晶片上的畫質沒有量過")


def room_for(gb, instead):
    """Whether a conversion of this size fits on the disk; says so when not, and setup goes on without it."""
    free = shutil.disk_usage(MODELS).free / 1e9
    if free < gb + 5:
        say(f"   ⚠️ 硬碟剩 {free:.0f} GB，轉換要 {gb + 5} GB：這次跳過，{instead}；騰出空間後再跑一次 setup")
    return free >= gb + 5


def build_tts_q4():
    """The voice-line DiT: built from the BF16 Ref2VA DiT shard by shard (about 25 GB, under a minute), then every
    file checked against mac/ref2va-4bit.sha256. On a mismatch it is removed and voice lines keep the BF16 DiT."""
    manifest = read_manifest(TTS_Q4_MANIFEST)
    if tts_q4_ready():
        say("   已經有了")
        return
    if not ref_ready():
        say("   先要有 Ref2VA DiT（上一步），這次跳過")
        return
    licence()
    shutil.rmtree(TTS_Q4, ignore_errors=True)
    if not room_for(TTS_Q4_GB, "配音照樣用 BF16 的 DiT（較慢）"):
        return
    sh([PY, ENGINE / "scripts" / "build_stream_quant.py", "--src", REF_TRANSFORMER, "--out", TTS_Q4,
        "--bits", "4", "--group-size", "64", "--adaln-bits", "8"])
    bad = tree_mismatches(TTS_Q4, manifest)
    if bad:
        shutil.rmtree(TTS_Q4, ignore_errors=True)
        say(f"   ⚠️ 轉出來的檔案和 {TTS_Q4_MANIFEST.name} 對不上（{', '.join(bad[:3])}），已刪掉：配音照樣用 BF16 的 DiT（較慢）")
    else:
        say(f"   {len(manifest)} 個檔案 sha256 相符")


# ---------------------------------------------------------------- run
def last_status(log, skip_time=False):
    """The newest engine progress line worth showing (steps, stages). skip_time: pass over the /usr/bin/time -l
    counters printed after the engine exits (the image runner; the video runner keeps its old output)."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - 8192))
            tail = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    for line in reversed(tail):
        line = line.strip()
        if re.match(r"step \d+/\d+", line):
            return line
        if skip_time and (re.match(r"^\d+(\.\d+)?\s+real\b", line) or re.match(r"^\d+\s+[a-z][a-z ]*$", line)):
            continue
        if line and not line.startswith(("[transformers]", "Fetching")):
            return line[:80]
    return ""


def here_s(m6_seconds):
    """An estimate for the 24 GB M6 as this Mac's; unchanged on a chip nobody timed (estimate_measured)."""
    a, b = CHIP_TIMES.get(chip_name(), (0.0, 1.0))
    return a + b * m6_seconds


def estimate_measured():
    return chip_name() in CHIP_TIMES


def fmt_estimate(seconds):
    return f"{seconds:.0f} 秒" if seconds < 120 else f"{seconds / 60:.0f} 分鐘"


def loudness_gain(log):
    """What the engine measured before its one gain, and the gain (its "audio loudness" line), or None."""
    m = re.search(r"audio loudness (\S+) LUFS, true peak (\S+) dBTP -> gain (\S+) dB",
                  Path(log).read_text(encoding="utf-8", errors="replace"))
    # silence reads "-inf": None, results.json stays valid JSON
    return {k: float(v) if "inf" not in v else None
            for k, v in zip(("lufs", "true_peak_dbtp", "gain_db"), m.groups())} if m else None


def peak_memory_gb(log):
    text = Path(log).read_text(encoding="utf-8", errors="replace")[-6000:]
    m = re.search(r"(\d+)\s+peak memory footprint", text)
    return round(int(m.group(1)) / 1e9, 2) if m else None


def stop_on_signal(signum, _frame):
    """SIGTERM / SIGHUP (a closed terminal, an agent's tool timeout) unwind like Ctrl-C, so the engine is stopped and
    results.json is written instead of the engine running on, orphaned, after this process is gone."""
    raise KeyboardInterrupt(f"signal {signum}")


# A track's silence comes in pieces of this size: in ffmpeg 4.4 `-shortest` stops only between two pieces, and the sound of the
# tail must end with its picture.
TAIL_PAD = "aresample=48000,apad=packet_size=1024"
FPS_FROM_0 = "fps=24:start_time=0"  # from the file's first moment, also when the picture starts after the sound


def conform(src, dest, width, height, has_audio, tail=None):
    """(The tail of) a video at 24 fps and the clip's size, always with a stereo track (as the Colab mode does). The sound
    is padded: with a track that ends first, `-shortest` drops the last frame, and the clip would go on from the one before."""
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error"]
    if tail:
        cmd += ["-sseof", f"-{tail}"]
    cmd += ["-i", str(src)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    cmd += ["-vf", f"fps=24,scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1",
            "-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0", "-af", TAIL_PAD, "-shortest",
            "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True)


# An extension pins the source's last frames. With "extend_from": "latent" in the job (or H3MAC_EXTEND=latent) an extension
# of a clip made here continues from that clip's own latent instead: the engine leaves the end of every clip in
# .h3mac/tails/<sha256 of the mp4>.safetensors (--save-tail; 1 to 5 MB) and starts the next one on it (--hold-tail), so
# nothing is encoded or drawn a second time. The name ties the file to exactly that mp4. A video from elsewhere, one that
# was edited, or another size has none: its last frames are pinned as always.
# Not the default: sharper and faster, but 3 of 23 joins changed to another picture in one step, and join_jumps() misses such a
# step in a fast tracking shot (12 clips it had never seen, 2026-12-24: the one bad join was not found).
EXTEND_FROM = ("pixels", "latent")


def tails_dir(work):
    return Path(work) / "tails"


def engine_holds_tails():
    """Whether the installed engine can save and hold a clip's latent end."""
    cli = ENGINE / "minimax_h3_mlx" / "generate_cli.py"
    return cli.is_file() and '"--hold-tail"' in cli.read_text(encoding="utf-8")


TAIL_FORMAT = "h3-clip-tail-1"  # the engine's clip_tail.FORMAT


def tail_canvas(path):
    """(width, height) of the clip a saved tail came from, read off its header; None when it is not one the engine
    takes: another format, a file that was cut short, or one with values that are no numbers."""
    try:
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            head = json.loads(f.read(size)) if 0 < size < 1 << 16 else {}
            whole = 8 + size + max(head[k]["data_offsets"][1] for k in ("video", "audio"))
            if head["__metadata__"]["format"] != TAIL_FORMAT or f.seek(0, 2) != whole:
                return None
            f.seek(8 + size)
            if not all(map(math.isfinite, array.array("f", f.read()))):
                return None
        shape = head["video"]["shape"]
        return shape[4] * 16, shape[3] * 16
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        return None


# A clip that continues from the latent now and then changes to another picture, at the join or a few frames after it (a talking
# head in front of a still camera: at the 8th frame). When that is seen, it is filmed once more from the source's last frames. JOIN_JUMP_MIN: grey levels of 255, for shots that
# stand still, less in dark ones; the jumps seen were 16-36, a still shot decoded anew changes by 2.7 at the join and nobody sees it.
JOIN_JUMP, JOIN_JUMP_MIN = 3, 6


def tail_for(clip, work, width, height, extend_from=None):
    """The saved end of `clip` when the job wants it and it can be held in a clip of this size, else None."""
    if (extend_from or os.environ.get("H3MAC_EXTEND")) != "latent" or not engine_holds_tails():
        return None
    path = tails_dir(work) / f"{sha256_file(clip)}.safetensors"
    return path if tail_canvas(path) == (width, height) else None


def keep_tail(tail, work, clips):
    """File the tail that the engine just wrote under each finished file that ends with it. What went wrong, or None:
    without it a later extension pins the last frames, the clip itself is fine. On a full disk nothing stays behind."""
    part = None
    try:
        if not tail.is_file():
            return None
        if tail_canvas(tail) is None:
            raise OSError(0, "檔案不完整")
        folder = tails_dir(work)
        folder.mkdir(parents=True, exist_ok=True)
        for clip in clips:
            dst = folder / f"{sha256_file(clip)}.safetensors"
            part = dst.with_suffix(".tmp")
            shutil.copy(tail, part)
            os.replace(part, dst)
    except OSError as e:
        return f"這一段的結尾資料沒有存好（{e.strerror or type(e).__name__}）：之後要接著它拍，會改用最後幾格畫面來接"
    finally:
        for left in filter(None, (tail, part)):
            with contextlib.suppress(OSError):
                left.unlink(missing_ok=True)
    return None


def tail_changed(plan, work):
    """Whether the file that this clip extends was made again after the clip was planned (an earlier job of the same batch
    can write the file that "extend" names): its saved end is then another one, or there is one now."""
    src = plan.get("extend_src")
    return bool(src) and tail_for(src["path"], work, plan["width"], plan["height"], plan.get("extend_from")) != plan.get("hold_tail")


def join_jumps(first, second):
    """Whether the picture jumps where `second` goes on from `first`: one step at the join or in the half second after it that
    stands out from the steps around it and leads to a picture that stays. A flash, a pan or a scene that starts to move does
    not. None when the frames cannot be read."""
    w, h, n = 96, 54, 12
    def frames(clip, *seek):
        raw = subprocess.run([ffmpeg_exe(), "-v", "error", *seek, "-i", str(clip), "-an", "-vf", f"scale={w}:{h},format=gray",
                              "-t", "1", "-f", "rawvideo", "-"], capture_output=True).stdout
        return [raw[k:k + w * h] for k in range(0, len(raw) - w * h + 1, w * h)]
    def change(a, b):
        return sum(abs(x - y) for x, y in zip(a, b)) / (w * h)
    row = frames(first, "-sseof", "-1")[-n - 1:] + frames(second)[:n + 1]
    if len(row) != 2 * n + 2:
        return None
    steps = [change(a, b) for a, b in zip(row, row[1:])]
    contrast = sum(statistics.pstdev(f) for f in row) / len(row)      # about 60 by day, 20 in a night shot
    usual = max(JOIN_JUMP * sorted(steps)[n], JOIN_JUMP_MIN * min(1, contrast / 50))
    for i in range(n, 2 * n + 1):
        least = max(usual, 2 * max(steps[i - 3:i] + steps[i + 1:i + 4]))
        if min(steps[i], change(row[i], row[min(i + 3, 2 * n + 1)]), change(row[i - 2], row[i + 1])) > least:
            return True
    return False


def frames_at_24(path):
    """How many frames a video has once it runs at 24 fps."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path), "-map", "0:v:0", "-vf", FPS_FROM_0, "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace")
    return int((re.findall(r"frame=\s*(\d+)", r.stderr) or ["0"])[-1])


def join_clips(first, second, dest, width, height, has_audio=True):
    """Join a clip and its continuation, which starts on the frame after the first one's last. The first may come from
    anywhere: it is brought to 24 fps and the size here. Each sound is cut or padded to its own picture, so every frame is
    there once and the sound stays in place (`-shortest` and a sound that is longer than its picture drop and repeat frames).
    A picture that starts after its sound is held from the start, as a player shows it."""
    graph, sound = [], ["0:a:0" if has_audio else "2:a:0", "1:a:0"]
    for k, p in enumerate((first, second)):
        frames = frames_at_24(p)
        if not frames:
            raise RuntimeError(f"讀不到 {Path(p).name} 的影格數")
        graph.append(f"[{k}:v:0]{FPS_FROM_0},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
                     f"setsar=1[v{k}];[{sound[k]}]aresample=48000:first_pts=0,"
                     f"aformat=channel_layouts=stereo,apad,atrim=end={frames / 24:.6f}[a{k}];")
    silence = [] if has_audio else ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(first), "-i", str(second), *silence, "-filter_complex",
                    "".join(graph) + "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]",
                    "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest)],
                   check=True, capture_output=True)


def run_job(j, plan, work, out_dir, t_batch, lock_fd=None):
    """One engine process under /usr/bin/time -l; progress every 10 s; the mp4 is decode-checked.
    The engine inherits the batch lock, so the lock is held as long as any engine runs."""
    jid = j["id"]
    tts = plan.get("kind") == "tts"
    log, prof, tmp = work / f"{jid}.log", work / f"{jid}.profile.json", work / f"{jid}{'.wav' if tts else '.mp4'}"
    src = plan.get("extend_src")
    if src:
        if plan.get("hold_tail"):
            say("   從上一段的原始畫面資料接著拍，不重畫接點")
        else:  # the source's last seconds at this clip's size: the engine pins their last frames and sound
            plan["tail"] = str(work / f"{jid}_tail.mp4")
            conform(src["path"], plan["tail"], plan["width"], plan["height"], src["has_audio"], tail=EXTEND_TAIL_S)
    cmd = ["/usr/bin/time", "-l"] + engine_cmd(plan, tmp, prof)
    new_tail = work / f"{jid}.tail.safetensors"
    new_tail.unlink(missing_ok=True)
    if not tts and engine_holds_tails():
        cmd += ["--save-tail", str(new_tail)]
    (work / f"{jid}.cmd.json").write_text(json.dumps(cmd, ensure_ascii=False, indent=1), encoding="utf-8")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        # its own process group: /usr/bin/time does not pass SIGTERM on, so the whole group is stopped together
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                pass_fds=(lock_fd,) if lock_fd is not None else (), start_new_session=True,
                                env=dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"))
        try:
            while True:  # wait, not sleep: the next job starts when this one ends, not at the next 10 s tick
                try:
                    proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    say(f"…{(time.time() - t_batch) / 60:.1f} 分鐘　正在做：{jid}（{last_status(log) or '載入中'}）")
        except BaseException:
            for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                try:
                    os.killpg(proc.pid, sig)
                    proc.wait(wait)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
            raise
    if tts:
        return tts_result(j, plan, proc, log, tmp, out_dir, t0)
    res = {"type": "video", "started": t0, "seconds_used": round(time.time() - t0, 1), "seed": plan["seed"],
           "final_prompt": plan["prompt"][:4000], "mode": plan["mode"], "task": plan["task"],
           "width": plan["width"], "height": plan["height"],
           "frames": plan["frames"], "steps": plan["steps"], "nfe": plan["steps"] - 1, "profile": plan["profile_name"],
           "peak_memory_gb": peak_memory_gb(log), "model": plan.get("model", M.OFFICIAL), "weights": clip_weights(plan, cmd),
           "path": "quick" if plan.get("quick") else "fast" if plan.get("fast_path") else "standard",
           "first_canvas": "{}x{}".format(*plan.get("small_start") or (plan["width"], plan["height"])),
           "first_canvas_forwards": (plan.get("small_start") or (0, 0, 0))[2],
           "audio_only_forwards": 1 if "--audio-extra-steps" in cmd else 0,
           "sound_first_forwards": SOUND_STEPS if SOUND_FIRST in cmd else 0,
           "engine": f"minimax-h3-mac@{ENGINE_COMMIT[:12]}", "video_vae": plan["profile"]["vae"] + (" (W8A8 decoder)" if "--video-vae-w8a8" in cmd else "")}
    if plan.get("picture_prompt"):   # what the picture was made from: a sign that is missing in it was taken for speech
        res["picture_prompt"] = plan["picture_prompt"][:4000]
    if proc.returncode != 0 or not tmp.is_file():
        tail = Path(log).read_text(encoding="utf-8", errors="replace")[-1500:]
        return dict(res, status="error", error=f"引擎結束碼 {proc.returncode}：{tail}")
    info, err = media_check(tmp)
    res.update(info)
    if err:
        return dict(res, status="error", error=err)
    if plan.get("hold_tail") and join_jumps(src["path"], tmp):
        res["join_jumped"] = True
    dst = out_dir / f"{jid}.mp4"
    warn = list(plan["warnings"])
    if plan["task"] == "Ref2VA":
        res.update(references={"pictures": len(plan["ref_images"]), "audio": len(plan["ref_audios"])},
                   ref_image_size=REF_IMAGE_SIZE)
    if plan.get("drive"):  # the mp4's sound is the recording itself, cut or padded to the clip
        res.update(drive_audio=Path(plan["drive"]).name, audio_source="recording")
    if src:  # extension: the new part (pinned head already cut by the engine) joined onto the source
        part = out_dir / f"{jid}_part.mp4"
        shutil.copy(tmp, part)
        try:
            join_clips(src["path"], tmp, dst, plan["width"], plan["height"], src["has_audio"])
            joined, jerr = media_check(dst)
            if jerr:
                raise RuntimeError(jerr)
            res.update(part_file=part.name, part_duration=res.get("duration"), source=Path(src["path"]).name,
                       duration=joined.get("duration"), continued_from="latent" if plan.get("hold_tail") else "pixels")
        except (subprocess.CalledProcessError, RuntimeError) as e:
            err = e.stderr.decode("utf-8", "replace")[-300:] if getattr(e, "stderr", None) else str(e)
            shutil.copy(tmp, dst)
            warn.append(f"接回原片失敗，只交出新的那一段：{err}")
        finally:
            if plan.get("tail"):
                Path(plan["tail"]).unlink(missing_ok=True)
    else:
        shutil.copy(tmp, dst)
    lost = keep_tail(new_tail, work, [dst] + ([part] if src else []))
    if lost:
        warn.append(lost)
    res.update(status="done", file=dst.name, bytes=dst.stat().st_size)
    for path, anchor in plan.get("images", []):  # does the clip start / end on the keyframe?
        n = 0 if anchor == "first" else plan["frames"] - 1
        match = keyframe_match(dst, path, n, plan["width"], plan["height"])
        res[f"{anchor}_frame_match"] = match
        if match and match["psnr_db"] < 20:
            warn.append(f"{anchor} 那一格和圖片對不上（PSNR {match['psnr_db']} dB）：看一下")
    gain = None if src or plan.get("drive") else loudness_gain(log)
    if gain:
        res["audio_before_gain"] = gain
    if gain and gain["gain_db"] > LOUDNESS_WARN_GAIN_DB:
        warn.append(f"聲音原本很小（{gain['lufs']} LUFS），放大了 {gain['gain_db']} dB，雜訊也一起放大：聽一下")
    elif info.get("audio_mean_db") is not None and info["audio_mean_db"] < -60:
        warn.append(f"聲音幾乎是靜音（平均 {info['audio_mean_db']} dB）：聽一下")
    if warn:
        res["warning"] = "；".join(warn)
    return res


def with_set_titles(label, argv) -> str:
    """A label of the official weights, with the names of the community models that this engine command runs instead."""
    argv = [str(a) for a in argv]
    for flag, what, ours in (("--transformer", "Argus calibrated INT8 DiT", "{} DiT"),
                             ("--transformer", "MiniMax-H3 Ref2VA (MiniMax, ", "{} ("),
                             ("--text-encoder", "4-bit text encoder", "{} text encoder (4-bit)")):
        folder = Path(argv[argv.index(flag) + 1]) if flag in argv else MODELS
        if folder.parent.parent == MODELS / M.FOLDER:
            label = label.replace(what, ours.format(M.title(folder)))
    return label


def standard_weights(argv) -> str:
    """The weights of a clip on the FL2VA DiT that is not on the fast path, read off its engine command."""
    label = WEIGHTS.replace("INT8 DiT", "INT8 DiT (W8A8 store)") if "--w8a8-weights" in argv else WEIGHTS
    return label.replace("Turbo v4 step600 EMA (MLX)", PICTURE_TURBO_LABEL) if str(MODELS / PICTURE_TURBO) in map(str, argv) else label


def clip_weights(plan, argv) -> str:
    """results.json "weights" of a video job."""
    if plan["task"] == "Ref2VA":
        return ref_weights(argv)
    label = FAST_WEIGHTS if plan.get("fast_path") else standard_weights(argv)
    return with_set_titles(label, argv) + (" + Turbo v4 step600 EMA (sound)" if SOUND_FIRST in argv else "")


def ref_weights(argv) -> str:
    """The weights a Ref2VA-DiT job ran with, read off its engine command (W8A8 / 4-bit / BF16, which Turbo LoRA)."""
    import h3mac_audio as A
    label = A.weights_label(sys.modules[__name__], REF_WEIGHTS, argv)
    if str(REF_TURBO_VIDEO) in map(str, argv):
        label = label.replace(REF_TURBO_LABEL, REF_TURBO_VIDEO_LABEL)
    return with_set_titles(label, argv)


def tts_result(j, plan, proc, log, wav, out_dir, t0):
    """results.json entry of a tts job: the engine's WAV, cut after the lead-in like the Colab route."""
    argv = Path(log).with_name(f"{j['id']}.cmd.json")  # written by run_job and by the worker before the line runs
    res = {"type": "tts", "started": t0, "seconds_used": round(time.time() - t0, 1), "seed": plan["seed"],
           "final_prompt": plan["prompt"][:4000], "seconds": plan["seconds"], "frames": plan["frames"],
           "steps": plan["steps"], "nfe": plan["steps"] - 1, "voices": len(plan["voices"]), "tw2s": plan["tw2s"],
           "peak_memory_gb": peak_memory_gb(log), "canvas": "32x32 (sound only)", "model": plan.get("model", M.OFFICIAL),
           "weights": ref_weights(json.loads(argv.read_text(encoding="utf-8"))) if argv.is_file() else
           REF_WEIGHTS.replace("BF16 streamed", "4-bit built here") if plan.get("q4") else REF_WEIGHTS,
           "engine": f"minimax-h3-mac@{ENGINE_COMMIT[:12]}"}
    if proc.returncode != 0 or not wav.is_file():
        tail = Path(log).read_text(encoding="utf-8", errors="replace")[-1500:]
        return dict(res, status="error", error=f"引擎結束碼 {proc.returncode}：{tail}")
    warn = list(plan["warnings"])
    dst = out_dir / f"{j['id']}.wav"
    cut = G.lead_cut(G.level_curve(wav), **TTS_LEAD_CUT) if plan["lead_in"] else None
    if cut is not None:
        r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{cut:.2f}", "-i", str(wav), str(dst)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return dict(res, status="error", error=f"切掉開頭失敗：{r.stderr[-400:]}")
        res["lead_cut"] = round(cut, 2)
    else:
        shutil.copy(wav, dst)
        if plan["lead_in"]:
            warn.append("lead-in not found: listen to the first second (head eaten or filler)")
    info, err = media_check(dst)
    res.update(info)
    if err:
        return dict(res, status="error", error=err)
    res.update(status="done", file=dst.name, bytes=dst.stat().st_size)
    if info.get("audio_mean_db") is not None and info["audio_mean_db"] < -60:
        warn.append(f"聲音幾乎是靜音（平均 {info['audio_mean_db']} dB）：聽一下")
    if warn:
        res["warning"] = "；".join(warn)
    return res


def deferred_reason(job, jobs):
    """Why a job that waits on another job of this batch still cannot be planned when its turn comes."""
    order = {j["id"]: n for n, j in enumerate(jobs)}
    kinds = {j["id"]: j["type"] for j in jobs}
    refs = [str(r) for a in ("inputs", "voices") for r in job.get(a) or []]
    refs += [str(job[a]) for a in ("first", "last", "extend", "drive_audio") if job.get(a)]
    for r in refs:
        key = r[1:] if r.startswith("@") else r
        if key not in order:
            continue
        if order[key] > order[job["id"]]:
            return f"{r} 排在這一段後面，還沒做：把它移到前面再跑"
        if job.get("mode") == "frames" and r in (str(job.get("first")), str(job.get("last"))) and kinds[key] != "image":
            return f"{r} 不是圖片，不能當首格／尾格"
        if key in RUN_STATE["failed"]:
            return f"它要用的 {r} 沒有做出來（那一段失敗或被跳過）"
    return "它要用的 @id 素材沒有做出來（前面那一段失敗或被跳過）"


def run(args):
    m, base = load_manifest(args.manifest)
    m = skip_finished(m, base, args.force)
    ids = [j["id"] for j in m["jobs"]]
    RUN_STATE.update(pending=set(ids), failed=set(), pixels=set(), sizes={})
    plans = {}
    for j in m["jobs"]:
        plans[j["id"]] = plan_job(j, args.profile, base=base, batch_ids=ids)
        if j["type"] == "image":
            note_picture_size(j, plans[j["id"]])
    for p in plans.values():
        if "skip" not in p:
            p["profile_name"] = args.profile
    say("這一批：" + spec_summary(m, plans, args.profile))
    for line in waiting_warnings(m["jobs"], plans):
        say(line)
    vids = [j for j in m["jobs"] if j["type"] == "video" and "skip" not in plans[j["id"]]]
    lines = [j for j in m["jobs"] if j["type"] == "tts" and "skip" not in plans[j["id"]]]
    imgs = [j for j in m["jobs"] if j["type"] == "image" and "skip" not in plans[j["id"]]]
    if len(vids) >= 2 and not args.confirmed:
        sys.exit("兩支以上的影片：先把上面這行規格給使用者確認，確認後加 --confirmed 再跑")
    if (vids or lines or imgs) and not check(quiet=True):
        check()
        sys.exit(1)

    HOME.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "w")
    for last in (False, False, True):  # the web UI's queue tests this lock for an instant
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if not last:
                time.sleep(0.1)
                continue
            sys.exit(f"❌ 這台 Mac 已經有一批在跑（{LOCK}）：24 GB 一次只能跑一段，等它做完")
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop_on_signal)
    caffeinate = subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])  # no sleep while this batch runs
    work = base / ".h3mac"
    work.mkdir(exist_ok=True)
    out_dir = base / "out"
    out_dir.mkdir(exist_ok=True)
    results_path = out_dir / "results.json"
    try:  # jobs finished by an earlier run (skip_finished) keep their entries
        res = {k: v for k, v in json.loads(results_path.read_text(encoding="utf-8")).items()
               if k not in plans}
    except (OSError, ValueError):
        res = {}

    def save():
        results_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    t_batch = time.time()
    import h3mac_audio  # two or more voice lines in a row share one engine process
    tts_worker = h3mac_audio.TTSWorker(sys.modules[__name__])
    handled = set()

    def announce(k, plan):
        say(f"▶ {k['id']}：圖 {plan['task']}、{plan['width']}x{plan['height']}、{len(plan['images'])} 張參考圖、"
            f"{plan['rows']:,} 列、{IMAGE_SIGMAS} 次 DiT、seed {plan['seed']}，估計 {fmt_estimate(plan['estimate_s'])}")

    def record(kid, r):
        res[kid] = r
        save()
        RUN_STATE["pending"].discard(kid)
        if r["status"] != "done":
            RUN_STATE["failed"].add(kid)
        if r["status"] == "done":
            say(f"✅ {kid} → out/{r['file']}（{r['seconds_used']} 秒，記憶體峰值 {r.get('peak_memory_gb')} GB）")
            if r.get("warning"):
                say(f"   ⚠️ {r['warning']}")
        else:
            say(f"❌ {kid}：{r['error'][-600:]}")
            say(f"   完整紀錄：{work / (kid + '.log')}")

    try:
        for idx, j in enumerate(m["jobs"]):
            jid, plan = j["id"], plans[j["id"]]
            if jid in handled:
                continue
            # its files come from an earlier job of this batch, or that job just remade the clip it extends: plan it now
            if plan.get("deferred") or tail_changed(plan, work):
                plan = plan_job(j, args.profile, base=base, batch_ids=ids)
                if plan.pop("deferred", None):
                    plan = {"skip": deferred_reason(j, m["jobs"])}
                plan["profile_name"] = args.profile
                plans[jid] = plan
            if "skip" in plan:
                res[jid] = {"type": j["type"], "status": "skipped", "reason": plan["skip"]}
                if plan.get("unsupported") or plan["skip"] in {SKIP.get(t) for t in CAP_TYPES + ("image_engine",)}:
                    res[jid]["unsupported"] = True  # this Mac cannot make this kind: not a failure of the job
                say(f"⏭️ {jid}：{plan['skip']}")
                save()
                RUN_STATE["pending"].discard(jid)
                RUN_STATE["failed"].add(jid)
                continue
            if j["type"] == "image":
                group = [j]
                for k in m["jobs"][idx + 1:]:
                    pk = plans[k["id"]]
                    if (len(group) >= IMAGE_BATCH_MAX or k["type"] != "image" or pk.get("deferred")
                            or "skip" in pk or pk.get("model") != plan.get("model")):
                        break
                    group.append(k)
                if len(group) > 1:  # pictures ready to run together: one engine process (see IMAGE_BATCH_MAX)
                    for k in group:
                        announce(k, plans[k["id"]])
                        res[k["id"]] = {"type": "image", "status": "running"}
                    save()
                    handled.update(k["id"] for k in group)
                    try:
                        tts_worker.close()  # the pictures need the memory a kept voice-line worker holds
                        run_image_batch(group, plans, work, out_dir, t_batch, lock.fileno(), on_done=record)
                        save()  # the final seconds_used / process_seconds / peak of the group
                    except BaseException as e:
                        for k in group:
                            if res[k["id"]].get("status") == "running":
                                res[k["id"]] = {"type": "image", "status": "error",
                                                "error": f"中斷（{e or type(e).__name__}）：引擎已停止，這一張沒有完成"}
                        raise
                    if m.get("stop_on_error") and any(res[k["id"]]["status"] != "done" for k in group):
                        break
                    continue
                announce(j, plan)
            else:
                say(f"▶ {jid}：{plan['task']}、{plan['width']}x{plan['height']}、{plan['frames']} 格、{forwards(plan)}、"
                    f"seed {plan['seed']}，估計 {fmt_estimate(plan['estimate_s'])}")
            res[jid] = {"type": j["type"], "status": "running"}
            save()
            try:
                if j["type"] == "image":
                    tts_worker.close()  # the image job needs the memory a kept voice-line worker holds
                    res[jid] = run_image_job(j, plan, work, out_dir, t_batch, lock.fileno())
                elif h3mac_audio.wants_worker(sys.modules[__name__], m["jobs"], j, plans, tts_worker):
                    res[jid] = tts_worker.run(j, plan, work, out_dir, t_batch, lock.fileno())
                else:
                    tts_worker.close()
                    res[jid] = run_job(j, plan, work, out_dir, t_batch, lock.fileno())
                    if res[jid].get("join_jumped"):  # the first take is finished and stays unless the second one is too
                        first, second = res[jid], {}
                        RUN_STATE["pixels"].add(jid)
                        again = plan_job(j, args.profile, base=base, batch_ids=ids)
                        if "skip" not in again and not again.get("deferred"):
                            say("   接點的畫面跳了一下：改用原片最後幾格畫面來接，再拍一次")
                            try:
                                second = run_job(j, dict(again, profile_name=args.profile), work, out_dir, t_batch, lock.fileno())
                            except subprocess.CalledProcessError:  # ffmpeg could not cut the source's last frames
                                pass
                        if second.get("status") == "done":
                            res[jid] = second
                        else:
                            first["warning"] = "；".join(filter(None, [first.get("warning"), "接點的畫面跳了一下，沒有重拍成功："
                                                                      "交出的是第一次拍的，看一下接點"]))
                        res[jid].update(started=first["started"], join_jumped=True,
                                        seconds_used=round(first["seconds_used"] + second.get("seconds_used", 0), 1))
            except BaseException as e:
                res[jid] = {"type": j["type"], "status": "error", "error": f"中斷（{e or type(e).__name__}）：引擎已停止，這一段沒有完成"}
                raise
            record(jid, res[jid])
            if res[jid]["status"] != "done" and m.get("stop_on_error"):
                break
    finally:
        tts_worker.close()
        caffeinate.terminate()
        caffeinate.wait()
        save()
        lock.close()
        RUN_STATE.update(pending=set(), failed=set(), pixels=set(), sizes={})
    done = sum(1 for v in res.values() if v.get("status") == "done")
    say(f"完成：{done}/{len(res)}，跳過 {sum(1 for v in res.values() if v.get('status') == 'skipped')}，"
        f"檔案在 {out_dir}")


# ---------------------------------------------------------------- capabilities
# What this install generates, for a job service in front of h3mac and for agents: `h3mac.sh caps`.
# A type beyond video is offered only when its <type>_ready() exists and says so; each returns (ok, reason) from
# file checks alone (no MLX import), so this answers in well under a second. A skip of such a type carries
# "unsupported": true in results.json, which a service counts apart from failures.
CAP_TYPES = ("image", "tts", "drive_audio")


def engine_ready():
    """(ok, reason): the pinned engine is installed and every file matches its manifest."""
    have = installed_version(ENGINE)
    if not PY.is_file() or have != ENGINE_COMMIT:
        return False, f"引擎不是這個 skill 要的 {ENGINE_COMMIT[:12]}（VERSION {str(have)[:12]}）：跑 setup"
    bad = tree_mismatches(ENGINE, read_manifest(ENGINE_MANIFEST))
    if bad:
        return False, f"引擎有 {len(bad)} 個檔案 sha256 不符（{', '.join(bad[:3])}）：跑 setup"
    return True, None


def tts_ready():
    """Voice lines need the Ref2VA weights (the 4-bit build and OpenCC only make them faster / read better)."""
    return (True, None) if ref_ready() else (False, SKIP["tts"])


def drive_audio_ready():
    """A locked recording runs on the Ref2VA stack (text or ref mode)."""
    return (True, None) if ref_ready() else (False, SKIP["drive_audio"])


def job_types(eng_ok, eng_why):
    """{type: {"ok", "modes", "reason"}} for the model set in use."""
    if eng_ok and IN_USE["set"] and IN_USE["set"]["problems"]:
        eng_ok, eng_why = False, not_whole(IN_USE["set"])
    refs = eng_ok and ref_ready()
    types = {"video": {"ok": eng_ok, "modes": {"text": eng_ok, "frames": eng_ok, "ref": refs, "extend": refs}}}
    if not eng_ok:
        types["video"]["reason"] = eng_why
    for t in CAP_TYPES:
        ready = globals().get(f"{t}_ready")
        try:
            r = ready() if ready else (False, SKIP[t])
            ok, why = r if isinstance(r, tuple) else (bool(r), None)   # a probe may answer (ok, reason) or a bool
            if t == "image" and not ok and not why and not image_engine_ready():
                why = SKIP["image_engine"]
        except Exception as e:  # one broken probe must not hide the other types
            ok, why = False, f"{t}_ready: {type(e).__name__}: {e}"
        types[t] = {"ok": bool(ok and eng_ok)}
        if not types[t]["ok"]:
            types[t]["reason"] = (why or SKIP.get(t, "")) if eng_ok else eng_why
    return types


def installed_sets():
    """The names a job's "model" can have here: official, every set under models/community, and the install's own choice."""
    return list(dict.fromkeys([M.OFFICIAL, *M.names(MODELS), default_model()]))


def capabilities():
    """"types" and "fast_path": what a job that names no model gets. "models": every set, whole or not, with its own types."""
    eng_ok, eng_why = engine_ready()
    models, default = [], {}
    for name in installed_sets():
        with using_model(name) as ours:
            row = {"name": name, "title": ours["title"] if ours else "MiniMax", "default": name == default_model(),
                   "ok": not (ours and ours["problems"]), "types": job_types(eng_ok, eng_why)}
            if ours:
                row["parts"] = ours["parts"]
            if not row["ok"]:
                row["reason"] = not_whole(ours)
            if row["default"]:
                default = {"fast_path": row["ok"] and fast_path_ready(), "types": row["types"]}
            models.append(row)
    return {"skill": installed_version(SKILL), "engine": installed_version(ENGINE), "engine_pin": ENGINE_COMMIT,
            **default, "models": models, "job_fields": FIELDS}


def plan_report(args):
    """`plan`: what `run` would do with a manifest, as JSON; nothing is generated, no lock is taken. A seed the
    manifest leaves open is drawn again by `run`."""
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries only the JSON
        m, base = load_manifest(args.manifest)
        ids = [j["id"] for j in m["jobs"]]
        plans = {}
        for j in m["jobs"]:  # like `run`: a clip that starts from a picture of the batch takes that picture's shape
            plans[j["id"]] = plan_job(j, args.profile, base=base, batch_ids=ids)
            if j["type"] == "image":
                note_picture_size(j, plans[j["id"]])
        RUN_STATE["sizes"].clear()
        summary = spec_summary(m, plans, args.profile)
    keys = ("task", "mode", "width", "height", "seconds", "frames", "steps", "estimate_s", "seed", "warnings",
            "fast_path", "quick", "picture_prompt", "rows")
    jobs = []
    for j in m["jobs"]:
        p = plans[j["id"]]
        row = {"id": j["id"], "type": j["type"], "model": job_model(j)}
        if "skip" in p:
            row["skip"] = p["skip"]
        else:
            row.update({k: p[k] for k in keys if p.get(k) is not None})
            if p.get("deferred"):
                row["deferred"] = True  # its input comes from an earlier job of the batch: planned again at run time
            if "steps" in p and j["type"] != "image":
                row["nfe"] = p["steps"] - 1
            if "seed" not in j:
                row["seed_fixed"] = False
        jobs.append(row)
    vids = [r for r in jobs if r["type"] == "video" and "skip" not in r]
    print(json.dumps({"profile": args.profile, "summary": summary, "needs_confirmation": len(vids) >= 2,
                      "estimate_s": round(sum(r.get("estimate_s") or 0 for r in jobs), 1),
                      "estimate_measured": estimate_measured(), "jobs": jobs},
                     ensure_ascii=False, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description="H3 Mac mode (MLX on Apple Silicon)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("caps")
    s = sub.add_parser("setup")
    s.add_argument("--accept-license", action="store_true",
                   help="同意 MiniMax H3 Community License（條款重點照樣印出；AI 先給使用者看過、使用者同意後才加）")
    s.add_argument("--model", metavar="NAME", help="也做好這一組社群模型，例如 v3（下載約 136 GB，做好約 64 GB；見 localguide.md）")
    sl = sub.add_parser("slim", help="say which 63 GB only setup needed; --yes deletes them")
    sl.add_argument("--yes", action="store_true")
    sub.add_parser("warm-cache", help="build the AdaLN cache entries of every tts / drive_audio job shape")
    r = sub.add_parser("run")
    r.add_argument("manifest")
    r.add_argument("--confirmed", action="store_true")
    r.add_argument("--force", action="store_true")
    r.add_argument("--profile", choices=sorted(PROFILES), default="preview")
    pl = sub.add_parser("plan", help="what run would do (JSON), nothing generated")
    pl.add_argument("manifest")
    pl.add_argument("--profile", choices=sorted(PROFILES), default="preview")
    u = sub.add_parser("ui", help="local web UI")
    u.add_argument("--host", default=None, help="bind address (default 127.0.0.1; any other address needs --lan)")
    u.add_argument("--port", type=int, default=0, help="default 7865 (the next free one if taken)")
    u.add_argument("--lan", action="store_true", help="reachable from your own phone on this network: token + QR")
    u.add_argument("--open", action="store_true", help="open the page in the default browser")
    sub.add_parser("mcp", help="MCP server on stdio")
    args = ap.parse_args()
    if args.cmd == "plan":
        plan_report(args)
        return
    if args.cmd in ("ui", "mcp"):  # leave like Ctrl-C: a licence record kept for this run only goes with the server
        signal.signal(signal.SIGTERM, stop_on_signal)
    if args.cmd == "ui":
        import h3ui
        sys.exit(h3ui.serve(host=args.host, port=args.port, lan=args.lan, open_browser=args.open))
    if args.cmd == "mcp":
        import h3mcp
        sys.exit(h3mcp.serve())
    if args.cmd == "check":
        sys.exit(0 if check() else 1)
    if args.cmd == "slim":
        sys.exit(slim(args))
    if args.cmd == "caps":
        print(json.dumps(capabilities(), ensure_ascii=False, indent=1))
        return
    if args.cmd == "warm-cache":
        import h3mac_audio
        sys.exit(h3mac_audio.warm_cache(sys.modules[__name__]))
    extra = args.model if args.cmd == "setup" and args.model != M.OFFICIAL else None
    if extra and not M.NAME.fullmatch(extra):
        sys.exit(f"❌ --model {extra}：模型組的名稱要{M.NAME_RULE}")
    if extra and extra not in M.KNOWN:
        sys.exit(f"❌ --model {extra}：{ONLY_KNOWN}（見 localguide.md 的「社群模型組」）")
    try:
        {"setup": setup, "run": run}[args.cmd](args)
        if extra and not add_model_set(extra):
            sys.exit(1)
    except KeyboardInterrupt as e:  # Ctrl-C, SIGTERM, SIGHUP: the engine is already stopped, results.json written
        say(f"⏹ 中止（{e or 'Ctrl-C'}）：引擎已停止，做好的段落在 out/，results.json 記下了中斷的那一段")
        sys.exit(130)


if __name__ == "__main__":
    main()
