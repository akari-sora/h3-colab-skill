# -*- coding: utf-8 -*-
"""Mac mode: the same manifests as h3run.py / h3local.py, generated on this Apple Silicon Mac with MLX.

No Colab, no ComfyUI, no NVIDIA. The engine is minimax-h3-mac (Argus-AiTeam, Apache-2.0): MiniMax-H3 FL2VA
with the Argus calibrated INT8 DiT, a 4-bit streamed text encoder and the native MLX Turbo v4 LoRA, streamed
block by block so a 24 GB Mac can run it. Start it through h3mac.sh (it brings uv and Python 3.12; a Mac
without Xcode's command line tools has no working python3 or git).

  sh h3mac.sh check                         engine, weights, ffmpeg, free memory and disk
  sh h3mac.sh setup [--accept-license]      accept the model licence, then install / download what is missing
                                            (idempotent; ~200 GB of downloads once, ~280 GB on disk)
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
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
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
from h3run import load_manifest, skip_finished                            # noqa: E402  same schema checks
import h3license                                                           # noqa: E402  model licence gate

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
# 480P area, with the int8 parts, False = larger, with the bit-identical switches only. M6 24 GB, 2026-12-22, one run each,
# measured engine time and the estimate without RUNNER_S: quality text 415 / 415 s, first frame 244 / 245, first + last
# 266 / 268, one reference picture 267 / 268, nine 484 / 491, 480P text for 10 s 644 / 647, 720P text 1002 / 1002.
MEASURED_FASTER = {True: {"s_per_nfe": 48.4, "fixed_s": 28.0, "power": 1.68},
                   False: {"s_per_nfe": 68.2, "fixed_s": 74.3, "power": 1.45}}
PICTURE_FIXED_S = 5.0    # each keyframe or reference picture: vision tower, float32 VAE encode
REF_NFE_FACTOR = 1.11    # a forward of the Ref2VA DiT (W8A8 store) against the FL2VA DiT's at the same number of rows
RUNNER_S = 7.0           # a job around the engine: planning, checks, copies (4-10 s on three jobs of a 24 GB M6)
# Keyframes (mode "frames"): the streamed text encoder takes the vision tower from the BF16 text_encoder; the
# language layers stay 4-bit (same frames, same frame-0 PSNR as BF16, 2 GB lower peak). Keyframes add ~25 s
# (vision tower + float32 VAE encode before the DiT) and 405 conditioning rows per keyframe at 480P.
# Fast path for the preview profile (measured 2026-12-20 on the M6 24 GB, 864x480 5 s, interleaved n=3: 113 s vs
# 443 s for the 4-NFE preview, 3.91-3.93x; about 104 s with --video-vae-w8a8 fused and --dit-cache-mb 6144). The
# two-step pDMD LoRA, the first forward on a 448x256 draft, W8A8 projections, one audio-only extra forward, and the
# bit-identical speed switches. Only for what was measured: text jobs at 864x480 and 480x864 (480P, 16:9 and 9:16), 124
# frames (5 s); 9:16 on 2026-12-22, M5 Ultra: 116 -> 24.5 s, against the same LoRA without the draft over two prompts and
# two seeds sharpness 0.82-2.00x, flicker 0.55-1.09x, DNSMOS OVRL not lower, every word spoken.
# Anything else (keyframes, references, other sizes, longer clips) keeps the 4-NFE preview. Off when the pDMD LoRA or the
# W8A8 store is missing (setup makes both, build_fast_weights), or with H3MAC_FAST_PATH=0.
FAST_LORA = "pdmd/2nfe/lora_model_0.safetensors"
FAST_LORA_ASSET = ("pdmd/2nfe", "pdmd2026/pdmd_2NFE_lora", "3bc1bf125da77483a5d7819dae6b745b0404dadf",
                   ["lora_model_0.safetensors"], ["lora_model_0.safetensors"])
FAST_LORA_SHA256 = "3179e630c3fbd96b9ad7aec3a54fe23fa0ddc63e4afb64607f10cdb3d05c862a"
FAST_W8A8 = "H3-W8A8-hadamard"
FAST_W8A8_MANIFEST = MAC / "fl2va-w8a8.sha256"  # the 50 block files
FAST_W8A8_GB = 20  # 19.3 GB, written beside the store and renamed when every file is right
REF_DOWNLOAD_GB = 68  # the Ref2VA DiT and its LoRA, which setup downloads right after that
FAST_DRAFT = {(864, 480): "448x256", (480, 864): "256x448"}
FAST_FRAMES = 124
FAST_EST_S = 100.0  # the whole job; the engine alone 91 s (480x864, M6 24 GB, 2026-12-22), 89 s (864x480)
# one int8 GEMM tile for the fast path's W8A8 projections (engine --w8a8-tile, same output bits): M6, fox fast path,
# interleaved: 95.8 s median -> 92.6 s, mp4 259629a7 / wav 4255ecff unchanged. Not for pictures: a 2K picture
# was slower with it (8.84 -> 9.6 s per forward).
FAST_W8A8_TILE = "128/64/4/2"
# the DiT's fc2 (K = 14,336) as 2 K-slices plus one exact reduction (engine --w8a8-fc2-split-k, same output bits):
# M6 fox fast + tile 92.15 -> 90.22 s median (n=3 interleaved; the profile shows fc2 about -1.5 s per clip, within the
# run-to-run spread, so no new multiple is claimed), mp4 259629a7 / wav 4255ecff unchanged; M5 Ultra neutral.
FAST_FC2_SPLIT_K = "2"
# five engine switches that change only how the same numbers are computed (same output bits on the M6 and the M5 Ultra): the 448x256
# draft forward's attention in one SDPA call (one head per call stays from 8,000 rows, where it is faster on the M6), no
# extra sync after each video VAE decoder block, and three W8A8 fusions (the block's gated residual in the out / fc2 GEMM
# epilogue, the LoRA SwiGLU and the AdaLN affine inside the next projection's rotate-and-quantize). Fast path, fox clip,
# interleaved n=3, 2026-12-21: M5 Ultra 25.09 -> 23.32 s median; M6 24 GB 89.49 -> 89.03 s, peak 8.97 -> 8.63 GB.
FAST_EXACT_SWITCHES = ["--sdpa-serial-heads-min-rows", "8000", "--video-vae-no-block-eval", "--w8a8-fused-residual",
                       "--w8a8-fused-swiglu-quant", "--w8a8-fused-adaln-quant"]
FAST_WEIGHTS = "MiniMax-H3 FL2VA + Argus calibrated INT8 DiT (W8A8 store) + 4-bit text encoder + pDMD 2-NFE LoRA"
CACHE = HOME / "cache"


def fast_parts_on():
    """H3MAC_FAST_PATH=0: no clip takes the fast path or any part of it; text, keyframe and reference clips run the
    commands they had before (tests/stock_argv_off.json)."""
    return os.environ.get("H3MAC_FAST_PATH", "1") != "0"


def int8_ready():
    """The W8A8 store of the FL2VA DiT is complete (the engine would stop, or mix two paths, on one with missing
    blocks) and H3MAC_FAST_PATH is not 0."""
    return fast_parts_on() and not fast_w8a8_missing()


def fast_path_ready():
    return int8_ready() and (MODELS / FAST_LORA).is_file()


def fast_switches():
    """The fast path's video VAE decode (DRIVE_FAST_VAE: int8, not bit-identical), its two disk caches and its
    bit-identical switches, for a command with the W8A8 store."""
    return ["--video-vae-cache-mb", "256", *DRIVE_FAST_VAE,
            "--video-vae-decoder-only", "--video-vae-param-cache", str(CACHE / "vae-param"),
            "--text-encoder-fast-stream", "--adaln-disk-cache", str(CACHE / "adaln"),
            "--lora-fused-qkv", "--sdpa-out-concat", "--lora-fused-swiglu", "--lora-fused-residual",
            "--adaln-affine-metal", "--w8a8-prefetch", "--dit-cache-mb", "6144", "--w8a8-tile", FAST_W8A8_TILE,
            "--w8a8-fc2-split-k", FAST_FC2_SPLIT_K, *FAST_EXACT_SWITCHES]


def own_sound_loudness():
    """LOUDNESS with its limit, for a clip off the fast path; nothing while the installed engine does not know the limit."""
    cli = ENGINE / "minimax_h3_mlx" / "generate_cli.py"
    known = fast_parts_on() and cli.is_file() and LOUDNESS_MAX_GAIN[0] in cli.read_text(encoding="utf-8")
    return LOUDNESS + LOUDNESS_MAX_GAIN if known else []


# Every other clip keeps its route (Turbo v4, or the Ref2V Turbo: 4 NFE preview, 8 NFE quality) and runs it with the fast
# path's engine switches: the bit-identical ones (DRIVE_SAME_OUTPUT) always, and with plan["int8"] also the parts that are
# not bit-identical, only up to the 480P area, where they were compared with the clips before: the W8A8 store and the int8
# video VAE decode; for reference pictures, which have their own W8A8 store already (H3MAC_REF_W8A8), the int8 decode.
# H3MAC_FAST_PATH=0 turns all of it off (fast_parts_on). Reference videos and extensions keep their switches (not compared);
# a clip with a reference video does get the loudness below.
INT8_MAX_PIXELS = 864 * 480
# Their 6 GB buffer cache (--dit-cache-mb) only for a clip of at most this many rows: 5 s at 480P with one reference
# picture (15,795 rows, the largest it was measured with; M5 Ultra: peak 7.92 -> 10.79 GB with all the switches), plus a
# 5 s voice (400 rows). Larger clips run without it, also 480x480 for 10 s (16,200 rows).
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
# The Ref2VA DiT (MiniMax's own BF16 release, streamed block by block like the INT8 one) and its 4-step Turbo LoRA
# (Comfy-Org's ref2v_turbo_4step_v0.1, converted to the engine's layout). Optional: without them `ref` jobs are
# skipped and text / frames jobs still run.
REF_TRANSFORMER = MODELS / "MiniMax-H3" / "Ref2VA" / "transformer"
REF_TURBO = MODELS / "MiniMax-H3-Ref2V-Turbo-4step-v0.1-MLX"
REF_TURBO_SOURCE = {"repo": "Comfy-Org/MiniMax-H3", "revision": "4b53a35191437de05370da548e59aeabe2a5a09a",
                    "file": "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                    "sha256": "5b9ab5ade15d0775676d01a907268a69a1468dc6033b3b0d3ded5502f3ebb84c"}
REF_ASSETS = [
    ("MiniMax-H3", H3, "12253298adb81e36757eabebb81d2ba1c0cc70cc",
     ["Ref2VA/model_index.json", "Ref2VA/transformer/*"],
     ["Ref2VA/model_index.json", "Ref2VA/transformer/config.json", "Ref2VA/transformer/model.safetensors.index.json"]),
]
REF_WEIGHTS = "MiniMax-H3 Ref2VA (MiniMax, BF16 streamed) + 4-bit text encoder + Ref2V Turbo 4-step v0.1 (Comfy-Org, MLX)"
REF_IMAGE_SIZE = "match"  # ComfyUI's default: a reference picture is scaled down to the canvas area
# ComfyUI puts a reference video on the 768-pixel canvas of its own aspect ratio (a phone clip: 768x1344, about 54k
# packed rows next to a 480P 5 s clip, several times the time). Here it is scaled down to the clip's area instead,
# like a picture: about twice the rows of the clip alone.
REF_VIDEO_SIZE = "match"
# A reference video's float32 VAE encode: 327 s for 124 frames at 480x864 (encoder-only, 256-pixel tiles).
REF_VIDEO_ENCODE_S = 327.0 / (124 * 480 * 864)  # seconds per pixel-frame
# Measured with one picture and a 5 s 480x864 reference video next to a 480x864 5 s clip: 34,454 packed rows,
# 316 s per DiT step, 29 min, 13.3 GB peak. Step time grows with rows^1.45 and memory ~0.35 GB per 1k rows, so a
# reference-video job above this many rows (two such videos would be ~52k: ~50 min, ~19 GB, the MLX limit) is
# skipped with the numbers.
REF_VIDEO_MAX_ROWS = 40000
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
TTS_LEAD_CUT = {"min_lead": 0.12, "max_resume": 2.6, "min_start": 0.10, "max_lead": 0.5, "max_click": 0.03}
# Voice lines run a 4-bit build of the Ref2VA DiT, made here by setup from the BF16 one (the engine's
# scripts/build_stream_quant.py: attention / FFN at 4 bits, group 64, AdaLN at 8; every file checked against
# mac/ref2va-4bit.sha256): 32x32 forwards are short, so reading the BF16 weights (35 GB per forward) was the whole
# cost. Measured on the M6 24 GB, 5 s line, warm: BF16 49 s, 4-bit 20 s, 4-bit with its blocks kept between the four
# forwards (--dit-resident-gb, 12 GB, no swap) 18 s; same CER (0) and DNSMOS SIG (3.4 vs 3.5), speaker similarity
# 0.91 to the BF16 line of the same seed. Only voice lines use it; without it they run the BF16 DiT.
TTS_Q4 = MODELS / "MiniMax-H3-Ref2VA-MLX-4bit"
TTS_Q4_MANIFEST = MAC / "ref2va-4bit.sha256"
TTS_Q4_RESIDENT_GB = 12
# drive_audio: engine switches whose output is bit-identical (fused LoRA/AdaLN kernels, buffer recycling, faster text
# encoder stream, a decoder-only video VAE); the two caches are added with their paths
DRIVE_SAME_OUTPUT = ["--text-encoder-fast-stream", "--sdpa-out-concat", "--lora-fused-swiglu", "--lora-fused-residual",
                     "--adaln-affine-metal", "--dit-cache-mb", "6144", "--video-vae-cache-mb", "256",
                     "--video-vae-decoder-only"]
# ... and the fast path's video VAE decode: int8 fused decoder projections, fused Q/K norm, rotary cache, tighter tiles
# (not bit-identical: PSNR 44.5 dB / SSIM 0.988 against the exact decode, same lip sync by SyncNet)
DRIVE_FAST_VAE = ["--video-vae-fast-qk-norm", "--video-vae-rope-cache", "--video-vae-decode-overlap", "32",
                  "--video-vae-tight-tiles", "--video-vae-w8a8", "fused"]
# drive_audio on a Mac with the memory for it: all 50 BF16 blocks (38.5 GB) stay loaded after the first forward instead of
# being read again for every step (same output, md5 equal). M5 Ultra 256 GB, 480x864: 150 -> 80 s, 63 s with the fast
# VAE decode, peak 48 GB; the largest case at that size (15 s with a picture, 45,268 rows) 330 s, peak 57.1 GB, no swap.
# Only measured up to 480P: larger canvases stay streamed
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
    "ref": "這台 Mac 還沒有參考生成的權重（Ref2VA DiT 與它的 Turbo LoRA，約 68 GB）：跑 `sh h3mac.sh setup` 會下載。"
           "這一段沒有生成（純文字與頭尾格不受影響）。",
    "image": "這台 Mac 還沒有生圖的權重（P-Image-OSS：文字編碼器、圖片 VAE、LoRA，約 17 GB）："
             "跑 `sh h3mac.sh setup` 會下載。這一段沒有生成。",
    "image_engine": "裝好的 Mac 引擎還沒有生圖（scripts/generate_image.py）：更新 skill 後跑 `sh h3mac.sh setup` "
                    "換成含生圖的引擎版本。這一段沒有生成。" + OTHER_ROUTE,
    "tts": "這台 Mac 還沒有配音要用的權重（和參考生成同一組：Ref2VA DiT 與它的 Turbo LoRA，約 68 GB）："
           "跑 `sh h3mac.sh setup` 會下載。這一段沒有生成。",
    "drive_audio": "這台 Mac 還沒有鎖音要用的權重（和參考生成同一組：Ref2VA DiT 與它的 Turbo LoRA，約 68 GB）："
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
def canvas(job, profile):
    """(width, height) the way the Colab/local modes size a video (h3graph.dims), default resolution per profile."""
    res = job.get("resolution") or PROFILES[profile]["resolution"]
    return G.dims(job.get("aspect", "auto"), res)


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


def faster_estimate_s(width, height, seconds, steps, pictures=0, ref=False, rows=None):
    """Seconds of a text, keyframe or reference-picture (ref) job with the fast path's switches; None when it runs without
    them (H3MAC_FAST_PATH=0) or, for ref, without the W8A8 store. rows: what the references add, else counted from the
    number of pictures (a keyframe: its DiT rows and as many vision tokens, like a reference picture of the canvas's shape)."""
    import h3mac_audio as A
    small = width * height <= INT8_MAX_PIXELS
    if not fast_parts_on() or small and not int8_ready() or ref and not A.ref_w8a8_on(sys.modules[__name__]):
        return None
    m = dict(MEASURED_FASTER[small])
    m["s_per_nfe"] *= REF_NFE_FACTOR if ref else 1
    rows = pictures * ref_picture_rows(width, height, width, height) if rows is None else rows
    return RUNNER_S + pictures * PICTURE_FIXED_S + estimate_seconds(width, height, seconds, steps, m, rows)


def image_size(path):
    """(width, height) of a picture as ffmpeg's header reports it (no Pillow in this Python)."""
    ff = ffmpeg_exe()
    if not ff:
        return None
    head = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    m = re.search(r"Video: [^\n]*?(\d{2,5})x(\d{2,5})", head)
    return (int(m.group(1)), int(m.group(2))) if m else None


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
    p = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(src), "-frames:v", "1", "-vf", fit,
                        "-pix_fmt", "rgb24", str(dst)], capture_output=True, text=True)
    return p.returncode == 0 and Path(dst).is_file()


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
        p = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(path), "-frames:v", "1", "-pix_fmt", "rgb24",
                            str(oriented)], capture_output=True, text=True)
        size = image_size(oriented) if p.returncode == 0 else None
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
RUN_STATE = {"pending": set(), "failed": set()}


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
        r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-i", str(path), "-frames:v", "1", "-pix_fmt", "rgb24",
                            str(oriented)], capture_output=True, text=True)
        size = image_size(oriented) if r.returncode == 0 else None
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
            r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-sseof", "-1.5", "-i", str(path), "-update", "1",
                                "-pix_fmt", "rgb24", str(last)], capture_output=True, text=True)
            if r.returncode != 0 or not last.is_file():
                return None, f"extend：讀不到 {path.name} 的最後一格"
            src = {"path": str(path), "width": size[0], "height": size[1], "has_audio": has_audio, "seconds": secs,
                   "last_frame": {"kind": "image", "name": last.name, "path": str(last), "width": size[0],
                                  "height": size[1], "has_audio": False}}
    if deferred:
        width, height = canvas(job, profile)
        return {"deferred": True, "width": width, "height": height}, None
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


def tts_prompt(text, lead):
    """h3graph.tts_prompt with the dialogue converted in one batch. Returns (prompt, chars, converted?)."""
    seen = []
    G.tts_prompt(text, lead=lead, convert=lambda t: seen.append(t) or t)   # which lines would be converted
    done = tw2s_batch(seen)
    if seen and done is None:
        prompt, chars = G.tts_prompt(text, lead=lead, convert=None)
        return prompt, chars, False
    table = dict(zip(seen, done or []))
    prompt, chars = G.tts_prompt(text, lead=lead, convert=lambda t: table.get(t, t))
    return prompt, chars, bool(seen)


def tts_q4_ready():
    """The 4-bit voice-line DiT is complete (every file its manifest names; hashes are checked by setup)."""
    return TTS_Q4_MANIFEST.is_file() and all((TTS_Q4 / rel).is_file() for rel in read_manifest(TTS_Q4_MANIFEST))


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
    prompt, chars, converted = tts_prompt(job["prompt"], lead)
    seconds = G.tts_seconds(chars, job.get("seconds"), lead)
    width, height = TTS_SIZE
    plan = {"kind": "tts", "width": width, "height": height, "seconds": seconds, "frames": frames_for(seconds),
            "seed": G.pick_seed(job.get("seed"), rng), "steps": TTS_STEPS, "profile": dict(PROFILES[profile]),
            "prompt": prompt, "warnings": [], "mode": "tts", "task": "Ref2VA" if (voices or deferred) else "T2VA",
            "voices": voices, "lead_in": bool(lead), "tw2s": converted, "images": [], "q4": tts_q4_ready()}
    plan["estimate_s"] = TTS_EST_S[plan["q4"]]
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
        return {"deferred": True}, None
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
    """A clip from reference pictures (with or without voices): no reference video, not an extension."""
    return bool(plan.get("ref_images")) and not plan.get("ref_videos") and not plan.get("extend_src")


def remove_tree(path):
    """A folder, or the file or link that is in its place (a link's target stays)."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    else:
        shutil.rmtree(path, ignore_errors=True)


def ref_dit_ready():
    """The Ref2VA DiT: its config and every shard its index names."""
    index = REF_TRANSFORMER / "model.safetensors.index.json"
    if not (index.is_file() and (REF_TRANSFORMER / "config.json").is_file()):
        return False
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    return all((REF_TRANSFORMER / s).is_file() for s in shards)


def ref_ready():
    """The Ref2VA DiT and the converted Turbo LoRA are on disk."""
    return ref_dit_ready() and (REF_TURBO / "conversion_manifest.json").is_file()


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
IMAGE_WEIGHTS = ("MiniMax-H3 FL2VA + Argus calibrated INT8 DiT (W8A8 store) + P-Image-OSS LoRA, Qwen3-VL-4B text "
                 "encoder and image VAE decoder (PrunaAI)")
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


def image_ready():
    """The P-Image-OSS files (every text-encoder shard its index names) and one DiT route: the merged W8A8 store when
    it verifies, else the converted LoRA with the FL2VA W8A8 store. The merged route needs no LoRA files at all."""
    if not image_engine_ready():
        return False
    for folder, _, _, _, need in IMAGE_ASSETS:
        if not all((MODELS / folder / f).is_file() for f in need):
            return False
    index = IMAGE_DIR / "text_encoder" / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    if not all((index.parent / s).is_file() for s in shards):
        return False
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
    cmd = ["--p-image", str(IMAGE_DIR),
           "--checkpoint", str(MODELS / "MiniMax-H3" / "FL2VA"),
           "--transformer", str(MODELS / "MiniMax-H3-MLX-Argus-Calibrated-INT8"),
           *(["--w8a8-weights", str(IMAGE_MERGED)] if image_merged_ready()
             else ["--lora", str(IMAGE_LORA), "--w8a8-weights", str(MODELS / FAST_W8A8)]),
           "--memory-pressure-guard",
           "--max-rows", str(IMAGE_MAX_ROWS),
           "--adaln-disk-cache", str(CACHE / "adaln"), "--video-vae-param-cache", str(CACHE / "vae-param"),
           "--image-vae-cache", str(CACHE / "image-vae")]
    return cmd + image_memory_flags(rows=rows) + IMAGE_SPEED + ["--sdpa-serial-heads", image_sdpa_heads(rows),
                                                       "--extra-ref-max-pixels", str(IMAGE_EXTRA_REF_PIXELS)]


def image_engine_cmd(plan, output, report, prompt_file):
    """The image engine command line: the same DiT, W8A8 store and bit-identical speed switches as the fast path."""
    cmd = [str(PY), str(ENGINE / "scripts" / "generate_image.py"),
           "--prompt-file", str(prompt_file),
           "--width", str(plan["width"]), "--height", str(plan["height"]), "--seed", str(plan["seed"]),
           "--out", str(output), "--json", str(report)]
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
    return [str(PY), str(ENGINE / "scripts" / "generate_image.py"), "--batch", str(batch_file)] + image_shared_flags(
        max(p["rows"] for p in plans))


def image_result(plan, started, seconds_used, log):
    return {"type": "image", "started": started, "seconds_used": seconds_used, "seed": plan["seed"],
            "final_prompt": plan["prompt"][:4000], "task": plan["task"], "width": plan["width"],
            "height": plan["height"], "size": plan["size"], "pictures": len(plan["images"]), "rows": plan["rows"],
            "steps": IMAGE_SIGMAS, "peak_memory_gb": peak_memory_gb(log),
            "weights": IMAGE_MERGED_WEIGHTS if image_merged_ready() else IMAGE_WEIGHTS,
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


def plan_job(job, profile, rng=None, base=None, batch_ids=()):
    """What this Mac does with one manifest job: {"skip": reason} or the full engine plan, plus warnings."""
    t, mode = job.get("type"), job.get("mode", "ref")
    if t == "tts":
        return plan_tts(job, base, profile, rng, batch_ids)
    if t == "image":
        return plan_image(job, base, rng, batch_ids)
    if t != "video":
        return {"skip": SKIP[t]}
    if job.get("drive_audio"):
        return plan_drive_job(job, profile, rng, base, batch_ids)
    if mode not in ("text", "frames", "first_last", "ref"):
        return {"skip": f"未知的 mode：{mode}"}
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
            est = (not job.get("extend") and faster_estimate_s(refs["width"], refs["height"], seconds, p["steps"],
                                                               len(job["inputs"]), ref=True)
                   or estimate_seconds(refs["width"], refs["height"], seconds, p["steps"]) + KEYFRAME_FIXED_S)
            return {"deferred": True, "width": refs["width"], "height": refs["height"], "seconds": seconds,
                    "frames": frames_for(seconds), "steps": p["steps"], "profile": p, "estimate_s": est,
                    "warnings": [], "mode": mode, "task": "Ref2VA"}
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
            width, height = canvas(job, profile)
            est = (faster_estimate_s(width, height, seconds, p["steps"], sum(1 for a in ("first", "last") if job.get(a)))
                   or estimate_seconds(width, height, seconds, p["steps"]) + KEYFRAME_FIXED_S)
            return {"deferred": True, "width": width, "height": height, "seconds": seconds,
                    "frames": frames_for(seconds), "steps": p["steps"], "profile": p, "mode": mode, "task": "FL2VA",
                    "warnings": [], "estimate_s": est}
        kplan, images = plan_keyframes(job, base, profile, rng, frames_for(job.get("seconds", 10)) / 24)
        if images is None:
            return {"skip": kplan}
        width, height, seed, task, prompt = (kplan["width"], kplan["height"], kplan["seed"], kplan["task"],
                                             kplan["final_prompt"])
    if width * height > MAX_PIXELS:
        return {"skip": f"{job.get('resolution')} 是 {width}×{height}，超過 H3 的畫布上限（768×1344 像素），"
                        "引擎不收。改用 720P 以下。"}
    seconds = float(job.get("seconds", 10))
    frames = frames_for(seconds)
    if abs(frames / 24 - seconds) > 0.25:
        warnings.append(f"實際長度 {frames / 24:.2f} 秒（{frames} 格）：引擎把影格數補到 17n+5")
    if seconds < 5:
        warnings.append("短於 5 秒：引擎文件只寫 5–15 秒，短片沒有在這台 Mac 上驗證過")
    if seconds > 5.5 or width * height > 864 * 480:
        warnings.append(f"{width}×{height}、{frames / 24:.1f} 秒：這台 Mac 只量過這種大小的時間與記憶體"
                        "（720P 或 10 秒峰值約 11 GB），成品畫質只在 480P／5 秒驗證過，做好先看一下")
    if job.get("intensity", "off") != "off":
        warnings.append(f"intensity={job['intensity']}：動作 LoRA（Combat／Motion_Repair／SPEED）只有 ComfyUI 版有，"
                        "這一段照 off 生成")
    if "model_set" in job:
        warnings.append(f"model_set={job['model_set']}：Mac 版只有一組權重（{WEIGHTS}），兩個選項都用它")
    if job.get("fast") is False and p["steps"] < PROFILES["quality"]["steps"]:
        p = dict(PROFILES["quality"], resolution=p["resolution"])
        warnings.append("fast: false：這一段用 quality 的步數")
    est = (faster_estimate_s(width, height, seconds, p["steps"], len(images))
           or estimate_seconds(width, height, seconds, p["steps"]) + (KEYFRAME_FIXED_S if images else 0))
    plan = {"width": width, "height": height, "seconds": seconds, "frames": frames, "seed": seed,
            "steps": p["steps"], "profile": p, "prompt": prompt, "warnings": warnings, "mode": mode, "task": task,
            "images": images, "estimate_s": est}
    if (profile == "preview" and p["steps"] == PROFILES["preview"]["steps"] and mode == "text" and task == "T2VA"
            and (width, height) in FAST_DRAFT and frames == FAST_FRAMES and fast_path_ready()):
        plan.update(fast_path=True, steps=3, estimate_s=FAST_EST_S)
    if refs is not None:
        extra = sum(ref_picture_rows(*image_size(path), width, height) for path in refs["images"])
        extra += sum(2 * round(min(seconds, probe(a)[1] or seconds) * 40) for a in refs["audios"])
        extra += sum(ref_video_rows(vw, vh, vsecs, vsound, width, height, seconds)
                     for _, vw, vh, vsecs, vsound in refs["videos"])
        if refs["extend_src"]:
            extra += 7 * (height // 32) * (width // 32) + 80
        base_tokens = tokens_for(width, height, seconds)
        est = (REF_FIXED_S + estimate_seconds(width, height, seconds, p["steps"])
               + (p["steps"] - 1) * MEASURED["s_per_nfe"] * ((base_tokens + extra) ** 1.45 - base_tokens ** 1.45)
               / MEASURED["tokens"] ** 1.45
               + sum(ref_video_frames(v[3], seconds) for v in refs["videos"]) * width * height * REF_VIDEO_ENCODE_S)
        if refs["videos"]:
            rows = base_tokens + 2 * round(frames / 24 * 40) + extra + 600  # + target audio and ~600 text tokens
            if rows > REF_VIDEO_MAX_ROWS:
                return {"skip": f"參考影片讓這一段變成約 {rows:,} 列（這台 Mac 量過 34,454 列：29 分鐘、峰值 13.3 GB），"
                                f"估計約 {est / 60:.0f} 分鐘、記憶體約 {13.3 + (rows - 34454) * 0.35 / 1000:.0f} GB，"
                                f"超過這台 24 GB Mac 的上限（{REF_VIDEO_MAX_ROWS:,} 列）。參考影片剪短一點或只放一支、"
                                "這一段 480P、5 秒以內再試，或改用 Colab。"}
        plan.update(ref_images=refs["images"], ref_audios=refs["audios"], ref_videos=[v[0] for v in refs["videos"]],
                    extend_src=refs["extend_src"], estimate_s=est)
        if pictures_only(plan):
            plan["estimate_s"] = faster_estimate_s(width, height, seconds, p["steps"], len(refs["images"]), True, extra) or est
        if refs["extend_src"]:
            plan["warnings"].append(f"延伸：開頭 {EXTEND_FRAMES} 格（{EXTEND_FRAMES / 24:.2f} 秒）是原片結尾、會切掉，"
                                    f"新的部分約 {(frames - EXTEND_FRAMES) / 24:.1f} 秒，接回原片後放在 out/")
    if (width * height <= INT8_MAX_PIXELS and int8_ready() and not plan.get("fast_path")
            and (refs is None or pictures_only(plan))):
        plan["int8"] = True
    plan["dit_cache"] = tokens_for(width, height, seconds) + (extra if refs is not None else 0) <= DIT_CACHE_MAX_ROWS
    return plan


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
    p = dict(PROFILES[profile])
    if g.get("deferred"):
        seconds = float(job.get("seconds", 10))
        width, height = canvas(job, profile)
        return {"deferred": True, "width": width, "height": height, "seconds": seconds, "frames": frames_for(seconds),
                "steps": p["steps"], "profile": p, "estimate_s": REF_FIXED_S + estimate_seconds(width, height, seconds, p["steps"]),
                "warnings": [], "mode": job.get("mode", "ref"), "task": "Ref2VA"}
    width, height, seconds = g["width"], g["height"], float(g["seconds"])
    if width * height > MAX_PIXELS:
        return {"skip": f"{width}×{height} 超過 H3 的畫布上限（768×1344 像素），引擎不收。改用 720P 以下。"}
    frames = frames_for(seconds)
    warnings = []
    if g.get("unused_inputs"):
        warnings.append("inputs 裡沒有用 @ 點名的素材沒有用到：" + "、".join(g["unused_inputs"]))
    if job.get("intensity", "off") != "off":
        warnings.append(f"intensity={job['intensity']}：動作 LoRA 只有 ComfyUI 版有，這一段照 off 生成")
    if g["drive_seconds"] and g["drive_seconds"] > seconds + 0.05:
        warnings.append(f"錄音 {g['drive_seconds']:.2f} 秒，這一段只用前 {seconds:g} 秒（最長 {G.DRIVE_MAX_SECONDS:g} 秒）")
    if not re.search(r"<Audio \d+>", g["final_prompt"]):
        warnings.append("提示詞沒有提到 @音訊1（錄音）：嘴型照樣跟錄音走，但寫出誰在說／唱，畫面會比較對")
    est = REF_FIXED_S + estimate_seconds(width, height, seconds, p["steps"])
    return {"kind": "drive", "width": width, "height": height, "seconds": seconds, "frames": frames, "seed": g["seed"],
            "steps": p["steps"], "profile": p, "prompt": g["final_prompt"], "warnings": warnings,
            "mode": g["mode"], "task": "Ref2VA", "images": [], "ref_images": g["images"], "ref_audios": [g["drive_path"]],
            "ref_videos": [v[0] for v in g["videos"]], "extend_src": None, "drive": g["drive_path"], "estimate_s": est}


def sized(switches, plan):
    """The switches without the 6 GB buffer cache for a clip over DIT_CACHE_MAX_ROWS."""
    if plan["dit_cache"]:
        return switches
    at = switches.index("--dit-cache-mb")
    return switches[:at] + switches[at + 2:]


def engine_cmd(plan, output, profile_json):
    """The engine command line. Every switch is explicit (the engine's own presets change defaults)."""
    p = plan["profile"]
    fl2va = MODELS / "MiniMax-H3" / "FL2VA"
    cmd = [str(PY), str(ENGINE / "scripts" / "generate.py"), plan["prompt"],
           "--checkpoint", str(fl2va),
           "--transformer", str(MODELS / "MiniMax-H3-MLX-Argus-Calibrated-INT8"),
           "--text-encoder", str(MODELS / TE4),
           "--turbo-lora", str(MODELS / "MiniMax-H3-Turbo-v4-step600-EMA-MLX"),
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
           "--forward-profile-json", str(profile_json),
           "--output", str(output)]
    if p["guard"]:
        cmd.append("--memory-pressure-guard")
    if plan.get("fast_path"):
        cmd[cmd.index("--turbo-lora") + 1] = str(MODELS / FAST_LORA)
        cmd += ["--turbo-lora-alpha", "128", "--sigma-shift-video", "12", "--sigma-shift-audio", "6",
                "--draft-resolution", FAST_DRAFT[(plan["width"], plan["height"])], "--draft-upsample", "bilinear",
                "--w8a8-weights", str(MODELS / FAST_W8A8), "--fc2-split-k", "4", *LOUDNESS,
                "--audio-extra-steps", "1", "--audio-extra-context", "none", *fast_switches()]
        return cmd
    if plan.get("kind") == "tts":
        import h3mac_audio as A
        me = sys.modules[__name__]
        if A.ref_w8a8_on(me) and A.big_mac(me):  # W8A8 projections on the BF16 DiT, all blocks kept
            cmd[cmd.index("--transformer") + 1] = str(REF_TRANSFORMER)
            cmd[cmd.index("--memory-limit-gb") + 1] = f"{A.REF_W8A8_RESIDENT['memory_limit_gb']:g}"
            cmd += A.w8a8_args(me) + ["--dit-resident-gb", f"{A.REF_W8A8_RESIDENT['resident_gb']:g}"]
        else:
            cmd[cmd.index("--transformer") + 1] = str(TTS_Q4 if plan.get("q4") else REF_TRANSFORMER)
        if plan.get("q4") and "--w8a8-weights" not in cmd:
            cmd += ["--dit-resident-gb", str(TTS_Q4_RESIDENT_GB)]
        cmd[cmd.index("--turbo-lora") + 1] = str(REF_TURBO)
        cmd.remove("--require-muxed-mp4")
        cmd[cmd.index("--video-vae-dtype"):cmd.index("--video-vae-dtype") + 2] = []
        # no forward profiler: it synchronizes around every op, which at ~600 rows costs 1.7 s of a 18 s line (M6)
        cmd[cmd.index("--forward-profile-json"):cmd.index("--forward-profile-json") + 2] = []
        cmd += ["--audio-only", "--adaln-disk-cache", str(CACHE / "adaln"), "--text-encoder-fast-stream",
                # same output (md5 of the WAV unchanged, with and without a voice, 4-bit and BF16), one call per op
                # instead of one per head or per term
                "--lora-fused-swiglu", "--lora-fused-residual", "--adaln-affine-metal", "--sdpa-serial-heads", "0"]
        for path in plan["voices"]:
            cmd += ["--ref-audio", str(Path(path).resolve())]
        return cmd
    if plan.get("task") == "Ref2VA":
        cmd[cmd.index("--transformer") + 1] = str(REF_TRANSFORMER)
        cmd[cmd.index("--turbo-lora") + 1] = str(REF_TURBO)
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
            cmd += DRIVE_SAME_OUTPUT + DRIVE_FAST_VAE + ["--adaln-disk-cache", str(CACHE / "adaln"),
                                                         "--video-vae-param-cache", str(CACHE / "vae-param")]
            import h3mac_audio as A
            w8 = A.ref_w8a8_on(sys.modules[__name__])
            if ((total_memory_gb() or 0) >= DRIVE_RESIDENT["min_total_gb"]  # keep the BF16 blocks after their first forward
                    and plan["width"] * plan["height"] <= DRIVE_RESIDENT["max_pixels"]):
                res = A.REF_W8A8_RESIDENT if w8 else DRIVE_RESIDENT
                cmd[cmd.index("--memory-limit-gb") + 1] = f"{res['memory_limit_gb']:g}"
                cmd += ["--dit-resident-gb", f"{res['resident_gb']:g}"]
        elif pictures_only(plan) and fast_parts_on():
            cmd += sized(DRIVE_SAME_OUTPUT, plan) + (DRIVE_FAST_VAE if plan.get("int8") else [])
            cmd += ["--video-vae-param-cache", str(CACHE / "vae-param")]
        if plan.get("tail"):
            cmd += ["--context-video", str(Path(plan["tail"]).resolve()), "--context-frames", str(EXTEND_FRAMES),
                    "--context-audio-frames", str(EXTEND_AUDIO_FRAMES)]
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
        return cmd
    if plan.get("images"):
        # the vision tower lives in the BF16 text encoder (the 4-bit build drops it)
        cmd += ["--vision-encoder", str(fl2va / "text_encoder")]
        if KEYFRAME_TE == "bf16":
            cmd[cmd.index("--text-encoder") + 1] = str(fl2va / "text_encoder")
        for path, anchor in plan["images"]:
            cmd += ["--image", str(Path(path).resolve()), "--anchor", anchor]
    if plan.get("int8"):
        cmd += ["--w8a8-weights", str(MODELS / FAST_W8A8), "--fc2-split-k", "4", *sized(fast_switches(), plan)]
    elif fast_parts_on():
        cmd += sized(DRIVE_SAME_OUTPUT, plan) + ["--adaln-disk-cache", str(CACHE / "adaln"),
                                                 "--video-vae-param-cache", str(CACHE / "vae-param")]
    cmd += own_sound_loudness()
    return cmd


def spec_summary(m, plans, profile):
    vids = [(j, plans[j["id"]]) for j in m["jobs"] if j["type"] == "video"]
    run = [(j, p) for j, p in vids if "skip" not in p]
    lines = [(j, plans[j["id"]]) for j in m["jobs"] if j["type"] == "tts" and "skip" not in plans[j["id"]]]
    imgs = [plans[j["id"]] for j in m["jobs"] if j["type"] == "image" and "skip" not in plans[j["id"]]]
    skipped = [j["id"] for j in m["jobs"] if "skip" in plans[j["id"]]]
    secs = sum(p["seconds"] for _, p in run)
    sizes = sorted({f"{p['width']}x{p['height']}" for _, p in run})
    est = sum(p["estimate_s"] for _, p in run + lines) / 60 + sum(p["estimate_s"] for p in imgs) / 60
    line = (f"Mac（{profile}）：影片 {len(run)} 支（共 {secs:g} 秒，畫面 {'/'.join(sizes) or '-'}）"
            + (f"、配音 {len(lines)} 句（共 {sum(p['seconds'] for _, p in lines):g} 秒）" if lines else ""))
    if imgs:
        canvases = "/".join(sorted({f"{p['width']}x{p['height']}" for p in imgs}))
        line += f"、圖 {len(imgs)} 張（{canvases}）"
    line += f"，估計約 {est:.0f} 分鐘"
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
                miss += [str(Path(ix.parent.name) / s) for s in shards if not (ix.parent / s).is_file()]
        if miss:
            out.append(f"❌ 少模型 {repo}@{rev[:7]}：{', '.join(miss[:4])}")
            ok = False
    if not (MODELS / TE4 / "quant_config.json").is_file():
        out.append(f"❌ 還沒做 4-bit 文字編碼器：{MODELS / TE4}")
        ok = False
    if ok:
        out.append(f"✅ 模型齊全：{MODELS}")
    # optional: without them clips run without the fast path and pictures (LoRA route) are skipped
    lacking = [n for n, gone in (("pDMD LoRA", not (MODELS / FAST_LORA).is_file()), ("W8A8 區塊", fast_w8a8_missing())) if gone]
    out.append("✅ 快速路徑的兩份權重也裝好了" if not lacking else
               f"⚠️ 快速路徑少 {'、'.join(lacking)}：片段照舊跑（較慢）；跑 setup 會準備（約 21 GB）")
    # optional: without them ref / extend jobs are skipped, text and frames still run
    out.append("✅ 參考生成（Ref2VA DiT＋Ref2V Turbo）也裝好了：ref／extend、配音（tts）、鎖音（drive_audio）可以做"
               if ref_ready() else
               "⚠️ 沒有參考生成的權重：ref／extend、配音、鎖音工作會跳過（setup 會下載約 68 GB）")
    if ref_ready():
        out.append("✅ 配音用的 4-bit Ref2VA 也轉好了" if tts_q4_ready() else
                   "⚠️ 配音用的 4-bit Ref2VA 還沒轉：配音照做，用 BF16 的 DiT（約慢 2.5 倍）；跑 setup 會轉（不到一分鐘）")
    probe_cc = subprocess.run([str(PY), "-I", "-c", "import opencc"], capture_output=True) if PY.is_file() else None
    if probe_cc is not None and probe_cc.returncode != 0:
        out.append("⚠️ 引擎的 Python 沒有 OpenCC：配音的中文台詞不會先轉簡體（跑 setup）")
    out.append(("✅ 生圖（P-Image-OSS：合併好的 W8A8 store＋文字編碼器＋圖片 VAE）也裝好了" if image_merged_ready() else
                "✅ 生圖（P-Image-OSS：LoRA＋文字編碼器＋圖片 VAE）也裝好了") if image_ready() else
               "⚠️ 裝好的引擎還沒有生圖：image 工作會跳過（換成含生圖的引擎版本後再跑 setup）" if not image_engine_ready()
               else "⚠️ 沒有生圖的權重：image 工作會跳過（setup 會下載約 17 GB）")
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
        out.append(f"⚠️ {mem_line}：生成時記憶體峰值約 9–10 GB，先關掉吃記憶體的程式（瀏覽器、其他模型）")
    else:
        out.append(f"✅ {mem_line}")
    out.append(("✅" if disk > 5 else "⚠️") + f" 硬碟剩 {disk:.0f} GB" + ("" if disk > 5 else "（成品要空間）"))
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
    return ([ENGINE / ".venv" / "bin" / "hf", "download", repo, "--revision", rev, "--local-dir", MODELS / folder,
             "--max-workers", "8"] + [a for pat in include or [] for a in ("--include", pat)])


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
    say(f"③ 模型 → {MODELS}（第一次約 117 GB，參考生成另外約 68 GB）")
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
    if (MODELS / TE4 / "quant_config.json").is_file():
        say("   已經有了")
    else:
        sh([PY, ENGINE / "scripts" / "quantize_text_encoder.py", "--source", MODELS / "MiniMax-H3" / "FL2VA" / "text_encoder",
            "--output", MODELS / TE4, "--bits", "4", "--group-size", "64", "--num-layers", "50"])
    say(f"⑤ 快速路徑與生圖要的兩份權重：pDMD LoRA（1.4 GB）、FL2VA 的 W8A8 區塊（19 GB，在這台轉換）→ {MODELS}")
    build_fast_weights(env)
    say(f"⑥ 參考生成：Ref2VA DiT（約 66 GB）與 Ref2V Turbo LoRA → {MODELS}")
    for asset in REF_ASSETS:
        for attempt in (1, 2):
            try:
                sh(hf_download_cmd(asset), env=env)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    sys.exit(f"❌ {asset[1]} 下載失敗兩次，停止（再跑一次 setup 會接著下載）")
                say("   下載中斷，再試一次")
    if (REF_TURBO / "conversion_manifest.json").is_file():
        say("   Ref2V Turbo 已經轉好了")
    else:
        src_dir = MODELS / "comfy-loras"
        src = src_dir / REF_TURBO_SOURCE["file"]
        sh([ENGINE / ".venv" / "bin" / "hf", "download", REF_TURBO_SOURCE["repo"], REF_TURBO_SOURCE["file"],
            "--revision", REF_TURBO_SOURCE["revision"], "--local-dir", src_dir], env=env)
        digest = hashlib.sha256()
        with open(src, "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != REF_TURBO_SOURCE["sha256"]:
            sys.exit(f"❌ {src.name} 的 sha256 不對，停止")
        sh([PY, ENGINE / "scripts" / "convert_comfy_lora_to_mlx.py", "--source", src,
            "--config", REF_TRANSFORMER / "config.json", "--output-dir", REF_TURBO,
            "--source-repo", REF_TURBO_SOURCE["repo"], "--source-revision", REF_TURBO_SOURCE["revision"]])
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
    if image_merged_ready():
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


def conform(src, dest, width, height, has_audio, tail=None):
    """(The tail of) a video at 24 fps and the clip's size, always with a stereo track (as the Colab mode does)."""
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error"]
    if tail:
        cmd += ["-sseof", f"-{tail}"]
    cmd += ["-i", str(src)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    cmd += ["-vf", f"fps=24,scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1",
            "-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0", "-shortest",
            "-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True)


def join_clips(first, second, dest):
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(first), "-i", str(second), "-filter_complex",
           "[0:a]aresample=48000,aformat=channel_layouts=stereo[a0];[1:a]aresample=48000,aformat=channel_layouts=stereo[a1];"
           "[0:v][a0][1:v][a1]concat=n=2:v=1:a=1[v][a]",
           "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dest)]
    subprocess.run(cmd, check=True, capture_output=True)


def run_job(j, plan, work, out_dir, t_batch, lock_fd=None):
    """One engine process under /usr/bin/time -l; progress every 10 s; the mp4 is decode-checked.
    The engine inherits the batch lock, so the lock is held as long as any engine runs."""
    jid = j["id"]
    tts = plan.get("kind") == "tts"
    log, prof, tmp = work / f"{jid}.log", work / f"{jid}.profile.json", work / f"{jid}{'.wav' if tts else '.mp4'}"
    src = plan.get("extend_src")
    if src:  # the source's last seconds at this clip's size: the engine pins their last frames and sound
        plan["tail"] = str(work / f"{jid}_tail.mp4")
        conform(src["path"], plan["tail"], plan["width"], plan["height"], src["has_audio"], tail=EXTEND_TAIL_S)
    cmd = ["/usr/bin/time", "-l"] + engine_cmd(plan, tmp, prof)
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
           "peak_memory_gb": peak_memory_gb(log), "weights": ref_weights(cmd) if plan["task"] == "Ref2VA" else FAST_WEIGHTS if plan.get("fast_path") else
           WEIGHTS.replace("INT8 DiT", "INT8 DiT (W8A8 store)") if "--w8a8-weights" in cmd else WEIGHTS,
           "path": "fast" if plan.get("fast_path") else "standard",
           "audio_only_forwards": 1 if plan.get("fast_path") else 0,
           "engine": f"minimax-h3-mac@{ENGINE_COMMIT[:12]}", "video_vae": plan["profile"]["vae"] + (" (W8A8 decoder)" if "--video-vae-w8a8" in cmd else "")}
    if proc.returncode != 0 or not tmp.is_file():
        tail = Path(log).read_text(encoding="utf-8", errors="replace")[-1500:]
        return dict(res, status="error", error=f"引擎結束碼 {proc.returncode}：{tail}")
    info, err = media_check(tmp)
    res.update(info)
    if err:
        return dict(res, status="error", error=err)
    dst = out_dir / f"{jid}.mp4"
    warn = list(plan["warnings"])
    if plan["task"] == "Ref2VA":
        res.update(references={"pictures": len(plan["ref_images"]), "audio": len(plan["ref_audios"])},
                   ref_image_size=REF_IMAGE_SIZE)
    if plan.get("drive"):  # the mp4's sound is the recording itself, cut or padded to the clip
        res.update(drive_audio=Path(plan["drive"]).name, audio_source="recording")
    if src:  # extension: the new part (pinned head already cut by the engine) joined onto the conformed source
        part = out_dir / f"{jid}_part.mp4"
        shutil.copy(tmp, part)
        full_src = work / f"{jid}_src.mp4"
        try:
            conform(src["path"], full_src, plan["width"], plan["height"], src["has_audio"])
            join_clips(full_src, tmp, dst)
            joined, jerr = media_check(dst)
            if jerr:
                raise RuntimeError(jerr)
            res.update(part_file=part.name, part_duration=res.get("duration"), source=Path(src["path"]).name,
                       duration=joined.get("duration"))
        except (subprocess.CalledProcessError, RuntimeError) as e:
            err = e.stderr.decode("utf-8", "replace")[-300:] if getattr(e, "stderr", None) else str(e)
            shutil.copy(tmp, dst)
            warn.append(f"接回原片失敗，只交出新的那一段：{err}")
        finally:
            Path(plan["tail"]).unlink(missing_ok=True)
            full_src.unlink(missing_ok=True)
    else:
        shutil.copy(tmp, dst)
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


def ref_weights(argv) -> str:
    """The weights a Ref2VA-DiT job ran with, read off its engine command (W8A8 / 4-bit / BF16)."""
    import h3mac_audio as A
    return A.weights_label(sys.modules[__name__], REF_WEIGHTS, argv)


def tts_result(j, plan, proc, log, wav, out_dir, t0):
    """results.json entry of a tts job: the engine's WAV, cut after the lead-in like the Colab route."""
    argv = Path(log).with_name(f"{j['id']}.cmd.json")  # written by run_job and by the worker before the line runs
    res = {"type": "tts", "started": t0, "seconds_used": round(time.time() - t0, 1), "seed": plan["seed"],
           "final_prompt": plan["prompt"][:4000], "seconds": plan["seconds"], "frames": plan["frames"],
           "steps": plan["steps"], "nfe": plan["steps"] - 1, "voices": len(plan["voices"]), "tw2s": plan["tw2s"],
           "peak_memory_gb": peak_memory_gb(log), "canvas": "32x32 (sound only)",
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
    refs = [str(r) for r in (job.get("inputs") or [])] + [str(job[a]) for a in ("first", "last", "extend") if job.get(a)]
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
    RUN_STATE["pending"], RUN_STATE["failed"] = set(ids), set()
    plans = {j["id"]: plan_job(j, args.profile, base=base, batch_ids=ids) for j in m["jobs"]}
    for p in plans.values():
        if "skip" not in p:
            p["profile_name"] = args.profile
    say("這一批：" + spec_summary(m, plans, args.profile))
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
            if plan.get("deferred"):  # its files come from an earlier job of this batch: plan it now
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
                            or "skip" in pk):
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
                say(f"▶ {jid}：{plan['task']}、{plan['width']}x{plan['height']}、{plan['frames']} 格、{plan['steps'] - 1} 次 DiT、"
                    f"seed {plan['seed']}，估計 {plan['estimate_s'] / 60:.0f} 分鐘")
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
        RUN_STATE["pending"], RUN_STATE["failed"] = set(), set()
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


def capabilities():
    eng_ok, eng_why = engine_ready()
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
    return {"skill": installed_version(SKILL), "engine": installed_version(ENGINE), "engine_pin": ENGINE_COMMIT,
            "fast_path": fast_path_ready(), "types": types}


def plan_report(args):
    """`plan`: what `run` would do with a manifest, as JSON; nothing is generated, no lock is taken. A seed the
    manifest leaves open is drawn again by `run`."""
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries only the JSON
        m, base = load_manifest(args.manifest)
        ids = [j["id"] for j in m["jobs"]]
        plans = {j["id"]: plan_job(j, args.profile, base=base, batch_ids=ids) for j in m["jobs"]}
        summary = spec_summary(m, plans, args.profile)
    keys = ("task", "mode", "width", "height", "seconds", "frames", "steps", "estimate_s", "seed", "warnings",
            "fast_path", "rows")
    jobs = []
    for j in m["jobs"]:
        p = plans[j["id"]]
        row = {"id": j["id"], "type": j["type"]}
        if "skip" in p:
            row["skip"] = p["skip"]
        else:
            row.update({k: p[k] for k in keys if k in p})
            if p.get("deferred"):
                row["deferred"] = True  # its input comes from an earlier job of the batch: planned again at run time
            if "steps" in p and j["type"] != "image":
                row["nfe"] = p["steps"] - 1
            if "seed" not in j:
                row["seed_fixed"] = False
        jobs.append(row)
    vids = [r for r in jobs if r["type"] == "video" and "skip" not in r]
    print(json.dumps({"profile": args.profile, "summary": summary, "needs_confirmation": len(vids) >= 2,
                      "estimate_s": round(sum(r.get("estimate_s") or 0 for r in jobs), 1), "jobs": jobs},
                     ensure_ascii=False, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description="H3 Mac mode (MLX on Apple Silicon)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("caps")
    s = sub.add_parser("setup")
    s.add_argument("--accept-license", action="store_true",
                   help="同意 MiniMax H3 Community License（條款重點照樣印出；AI 先給使用者看過、使用者同意後才加）")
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
    if args.cmd == "caps":
        print(json.dumps(capabilities(), ensure_ascii=False, indent=1))
        return
    if args.cmd == "warm-cache":
        import h3mac_audio
        sys.exit(h3mac_audio.warm_cache(sys.modules[__name__]))
    try:
        {"setup": setup, "run": run}[args.cmd](args)
    except KeyboardInterrupt as e:  # Ctrl-C, SIGTERM, SIGHUP: the engine is already stopped, results.json written
        say(f"⏹ 中止（{e or 'Ctrl-C'}）：引擎已停止，做好的段落在 out/，results.json 記下了中斷的那一段")
        sys.exit(130)


if __name__ == "__main__":
    main()
