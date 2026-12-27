# -*- coding: utf-8 -*-
"""Model sets: which weights a job of h3mac.py runs on.

"official" is what `setup` installs. Any other name is a folder <models>/community/<name>/ that the engine's
scripts/convert_community_model.py makes from files the user downloads from their authors: transformer/ and w8a8/ (a
video model and its int8 store), text_encoder/, p-image/ (the text encoder for pictures) and set.json, which says which
of them the set has. What it does not have stays the official one. Each folder names its source in SOURCE.json.
Reads small files and sizes only: no hashes, no MLX. Standard library only.
"""
import json
import re
from pathlib import Path

OFFICIAL = "official"
FOLDER = "community"                                  # under models/
NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,40}")       # the names the engine's script takes
NAME_RULE = "小寫英數開頭，後面可以有 . _ -"
KNOWN = ("v3",)                                       # what `setup --model` makes: the engine's script has their sources
FORMAT = "minimax-h3-model-set-1"
BLOCKS = 50                                           # of H3's video model
PARTS = {"transformer": "影片模型", "text_encoder": "文字編碼器", "p-image": "生圖的文字編碼器"}


def read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def title(folder):
    """What the weights in this folder are, by the note that came with them."""
    return str(read_json(Path(folder) / "SOURCE.json").get("title") or Path(folder).parent.name)


def shards_missing(folder):
    """Why the weights of a folder are not all there, or None: its index and every file the index names."""
    names = read_json(folder / "model.safetensors.index.json").get("weight_map")
    if not isinstance(names, dict) or not names:
        return "沒有 model.safetensors.index.json"
    lost = sorted(n for n in set(names.values()) if not (folder / n).is_file())
    return f"少 {len(lost)} 個檔案（{', '.join(lost[:3])}）" if lost else None


def store_missing(folder, source):
    """Why the int8 store does not go with the video model made from this source (a sha256), or None."""
    manifest = read_json(folder / "w8a8_manifest.json")
    blocks = manifest.get("blocks")
    if not isinstance(blocks, dict) or len(blocks) != BLOCKS:
        return "還沒有做完"
    if (manifest.get("source") or {}).get("sha256") != source:
        return "是用另一個模型做的"
    try:
        lost = [e["file"] for e in blocks.values()
                if not (folder / e["file"]).is_file() or (folder / e["file"]).stat().st_size != e["bytes"]]
    except (KeyError, TypeError, OSError):
        return "w8a8_manifest.json 讀不懂"
    return f"少 {len(lost)} 個檔案或大小不對（{', '.join(lost[:3])}）" if lost else None


def read_set(models, name):
    """{"name", "title", "parts": {part: title}, "dirs": {part or "w8a8": folder}, "problems": [text]}. problems: why no job
    may run on it; empty when every part it says it has is whole."""
    folder = Path(models) / FOLDER / str(name)
    out = {"name": str(name), "title": str(name), "parts": {}, "dirs": {}, "problems": []}
    if not NAME.fullmatch(str(name)) or name == OFFICIAL:
        out["problems"].append(f"模型組的名稱不對（{NAME_RULE}）")
        return out
    note = read_json(folder / "set.json")
    parts = note.get("parts")
    if note.get("format") != FORMAT or not isinstance(parts, dict) or not any(parts.get(p) for p in PARTS):
        out["problems"].append(f"{folder} 沒有這一組（沒有讀得懂的 set.json）")
        return out
    out["title"] = str(note.get("title") or name)
    for part, label in PARTS.items():
        if not parts.get(part):
            continue                                  # the official one
        d = folder / part
        out["parts"][part], out["dirs"][part] = str(parts[part]), d
        source = read_json(d / "SOURCE.json").get("sha256")
        why = "還沒有做完（沒有 SOURCE.json）" if not source else shards_missing(d / "text_encoder" if part == "p-image" else d)
        if not why and part == "text_encoder" and not (d / "quant_config.json").is_file():
            why = "沒有 quant_config.json"
        if why:
            out["problems"].append(f"{label}（{part}）{why}")
        if part == "transformer":
            out["dirs"]["w8a8"] = folder / "w8a8"
            why = source and store_missing(folder / "w8a8", source)
            if why:
                out["problems"].append(f"{label}的 W8A8 區塊（w8a8）{why}")
    return out


def names(models):
    """The sets of this install, whole or not."""
    root = Path(models) / FOLDER
    return sorted(p.parent.name for p in root.glob("*/set.json") if NAME.fullmatch(p.parent.name)) if root.is_dir() else []
