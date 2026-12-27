#!/usr/bin/env python3
"""Release helper for the Apple Silicon (MLX) backend. Runs on a development machine with git.

  python3 install/mac_release.py engine <minimax-h3-mac checkout>
      Pin the engine for h3mac.py: the checkout's HEAD must be a clean commit on top of the upstream commit in
      h3-multimodal-colab/mac/engine.json ("base"). Writes engine.json (fork_commit), engine-patches/*.patch
      (git format-patch base..HEAD, a merge as one patch) and engine-manifest.sha256 (every tracked file of HEAD).

  python3 install/mac_release.py pack <out.tar.gz>
      The installable skill folder at this repo's HEAD (git archive), plus VERSION (the commit) and MANIFEST.sha256
      (every file), so `h3mac.sh check` on the target can tell whether the installed copy is exactly that commit.
"""
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SKILL = REPO / "h3-multimodal-colab"
MAC = SKILL / "mac"


def git(cwd, *args, binary=False):
    out = subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)
    return out.stdout if binary else out.stdout.decode()


def clean_head(cwd):
    if git(cwd, "status", "--porcelain", "--untracked-files=no").strip():
        sys.exit(f"{cwd}: commit or stash the changes first (the pin must be a commit)")
    return git(cwd, "rev-parse", "HEAD").strip()


def manifest_lines(files):
    """files: [(relative path, bytes)] -> shasum -a 256 style lines, sorted by path."""
    return "".join(f"{hashlib.sha256(data).hexdigest()}  {rel}\n" for rel, data in sorted(files))


def engine(checkout):
    checkout = Path(checkout).resolve()
    pin = json.loads((MAC / "engine.json").read_text(encoding="utf-8"))
    head = clean_head(checkout)
    git(checkout, "merge-base", "--is-ancestor", pin["base"], head)
    patches = MAC / "engine-patches"
    shutil.rmtree(patches, ignore_errors=True)
    patches.mkdir(parents=True)
    # media files (doc pictures, example clips) are binary: `patch` cannot rebuild them from a git binary hunk and the
    # engine never reads them, so the patches and the manifest both leave them out (a commit that only touched media
    # yields no patch at all)
    media = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".mp4", ".mov", ".wav", ".mp3")
    no_media = [f":(exclude,glob,icase)**/*{suffix}" for suffix in media]
    # The first parent's line, one patch per commit. format-patch leaves merges out, and with them the side branch and how it
    # was fitted in: a merge is written as one patch against its first parent.
    n = 0
    for sha in git(checkout, "rev-list", "--first-parent", "--reverse", f"{pin['base']}..{head}").split():
        if len(git(checkout, "show", "--no-patch", "--format=%P", sha).split()) == 1:
            made = git(checkout, "format-patch", "--no-signature", "--zero-commit", "--start-number", str(n + 1),
                       "-o", str(patches), f"{sha}^..{sha}", "--", ".", *no_media)
            n += bool(made.strip())
            continue
        text = git(checkout, "show", "--first-parent", "--format=email", "--stat", "--patch", sha, "--", ".", *no_media, binary=True)
        if b"\ndiff --git " in text:
            n += 1
            (patches / f"{n:04d}-merge-{sha[:12]}.patch").write_bytes(text)
    files = [(rel, git(checkout, "show", f"{head}:{rel}", binary=True))
             for rel in git(checkout, "ls-tree", "-r", "--name-only", head).splitlines()
             if not rel.lower().endswith(media)]
    (MAC / "engine-manifest.sha256").write_text(manifest_lines(files), encoding="utf-8")
    pin["fork_commit"] = head
    (MAC / "engine.json").write_text(json.dumps(pin, indent=1) + "\n", encoding="utf-8")
    print(f"engine pinned at {head[:12]}: {len(list(patches.glob('*.patch')))} patches, {len(files)} files")


def pack(out):
    head = clean_head(REPO)
    raw = git(REPO, "archive", "--format=tar", head, SKILL.name, binary=True)
    files = []
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(fileobj=io.BytesIO(raw)) as t:
        t.extractall(tmp, filter="data") if hasattr(tarfile, "data_filter") else t.extractall(tmp)
        root = Path(tmp) / SKILL.name
        for f in root.rglob("*"):
            if f.is_file():
                files.append((str(f.relative_to(root)), f.read_bytes()))
        (root / "VERSION").write_text(head + "\n", encoding="utf-8")
        (root / "MANIFEST.sha256").write_text(manifest_lines(files), encoding="utf-8")
        with tarfile.open(out, "w:gz") as t:
            t.add(root, arcname=SKILL.name)
    print(f"{out}: skill {head[:12]}, {len(files)} files + VERSION + MANIFEST.sha256")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("engine", "pack"):
        sys.exit(__doc__)
    {"engine": engine, "pack": pack}[sys.argv[1]](sys.argv[2])
