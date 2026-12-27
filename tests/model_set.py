# -*- coding: utf-8 -*-
"""A community model set as the engine's scripts/convert_community_model.py leaves it, with files of no size, for the tests."""
import json
from pathlib import Path

TITLES = {"transformer": "MiniMax-H3 Singularity V3", "text_encoder": "Qwen3-VL-32B Ultra Heretic for H3",
          "p-image": "Qwen3-VL-4B Heretic"}


def put(path, data=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def make_set(models, name="v3", parts=tuple(TITLES), title="Singularity V3 with the Heretic text encoders"):
    """models/community/<name> with these parts; returns the folder."""
    root = Path(models) / "community" / name
    put(root / "set.json", {"format": "minimax-h3-model-set-1", "name": name, "title": title,
                            "parts": {p: TITLES[p] if p in parts else None for p in TITLES}})
    for part in parts:
        folder = root / part
        put(folder / "SOURCE.json", {"title": TITLES[part], "sha256": part})
        weights = folder / "text_encoder" if part == "p-image" else folder
        put(weights / "model.safetensors.index.json", {"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}})
        put(weights / "one.safetensors")
        put(weights / "two.safetensors")
        put(folder / "config.json", {})
        if part == "text_encoder":
            put(folder / "quant_config.json", {})
        if part == "transformer":
            blocks = {str(i): {"file": f"block_{i:02d}.safetensors", "bytes": 3} for i in range(50)}
            put(root / "w8a8" / "w8a8_manifest.json", {"num_layers": 50, "source": {"sha256": part}, "blocks": blocks})
            for b in blocks.values():
                put(root / "w8a8" / b["file"], "abc")
    return root
