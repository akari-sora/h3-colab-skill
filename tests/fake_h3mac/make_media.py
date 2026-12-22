# -*- coding: utf-8 -*-
"""Small synthetic media for the fake runner and the UI tests: clip.mp4 (H.264 + AAC stereo), line.wav, pic.png,
plus voice.wav / ref.png / ref.mp4 to upload as inputs. Abstract patterns only (no people). Needs ffmpeg.

    python make_media.py DIR
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

JOBS = {
    "clip.mp4": ["-f", "lavfi", "-i", "gradients=s=864x480:d=3:r=24:speed=0.03:c0=0x0b1d3a:c1=0xf2a65a:c2=0x5ac8fa:n=3",
                 "-f", "lavfi", "-i", "sine=f=220:d=3:sample_rate=48000", "-ac", "2",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", "-movflags", "+faststart"],
    "ref.mp4": ["-f", "lavfi", "-i", "testsrc2=s=320x240:d=2:r=24", "-f", "lavfi", "-i", "sine=f=440:d=2",
                "-ac", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest"],
    "line.wav": ["-f", "lavfi", "-i", "sine=f=330:d=2:sample_rate=48000", "-ac", "2"],
    "voice.wav": ["-f", "lavfi", "-i", "sine=f=180:d=3:sample_rate=48000", "-ac", "1"],
    "pic.png": ["-f", "lavfi", "-i", "gradients=s=1024x1024:d=1:c0=0x1b2a49:c1=0xe76f51:c2=0xf4a261:n=3", "-frames:v", "1"],
    "ref.png": ["-f", "lavfi", "-i", "mandelbrot=s=640x640", "-frames:v", "1"],
    "last.png": ["-f", "lavfi", "-i", "gradients=s=864x480:d=1:c0=0x264653:c1=0x2a9d8f:n=2", "-frames:v", "1"],
}


def ffmpeg():
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        sys.exit("make_media: no ffmpeg (set FFMPEG or put it on PATH)")
    return exe


def make(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, args in JOBS.items():
        if not (out / name).is_file():
            subprocess.run([ffmpeg(), "-y", "-loglevel", "error"] + args + [str(out / name)], check=True)
    return out


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "media")
