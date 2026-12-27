"""NOTICE: every Hugging Face repository the skill downloads from or links to has an entry in the model table, the
table links only to Hugging Face (nothing is mirrored here) and names the licence text setup shows.

Standard library only; no network. A new model download or link anywhere in the skill fails this test until NOTICE
gets an entry for it.
"""
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import h3license  # noqa: E402

ID = r"[A-Za-z0-9][\w-]*/[A-Za-z0-9][\w.-]*[A-Za-z0-9]"
HF_LINK = re.compile(
    r"huggingface\.co/(?!api/|datasets/|spaces/|docs/|blog/|settings/|collections/|models[/?])(" + ID + ")")
HF_CMD = re.compile(r"\bhf download\s+(" + ID + ")")
QUOTED = re.compile(r"[\"'](" + ID + r")[\"']")
SKIP_DIRS = {"tests", "engine-patches", "node_modules", "__pycache__"}  # engine-patches: the engine's own NOTICE
SUFFIXES = {".md", ".py", ".json", ".sh", ".ps1", ".toml"}


def sources():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix in SUFFIXES:
                yield p


def notice_section():
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    body = text.split("Model weights (linked, never included)\n", 1)[1]
    return body.split("\nModel derivatives of MiniMax-H3", 1)[0]


def notice_repos():
    return {m.group(1) for line in notice_section().splitlines() if line.startswith("https://")
            for m in [HF_LINK.match(line[len("https://"):])] if m}


def needed_repos():
    linked, quoted = {}, {}
    for p in sources():
        text = p.read_text(encoding="utf-8", errors="replace")
        rel = str(p.relative_to(ROOT))
        for pat in (HF_LINK, HF_CMD):
            for m in pat.finditer(text):
                linked.setdefault(m.group(1), rel)
        if p.suffix in (".py", ".json"):
            for m in QUOTED.finditer(text):
                quoted.setdefault(m.group(1), rel)
    publishers = {r.split("/")[0] for r in linked} | {r.split("/")[0] for r in notice_repos()}
    linked.update({r: rel for r, rel in quoted.items() if r.split("/")[0] in publishers})
    return linked


class Notice(unittest.TestCase):
    def test_every_downloaded_or_linked_repo_has_an_entry(self):
        needed = needed_repos()
        for repo in ("MiniMaxAI/MiniMax-H3", "OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM",
                     "PrunaAI/P-H3-Image-Comfy", "water1234/MiniMax-H3-Turbo-v4-step600-EMA-MLX"):
            self.assertIn(repo, needed)  # the collector sees code downloads as well as links
        have = notice_repos()
        missing = sorted(f"{r} (from {where})" for r, where in needed.items() if r not in have)
        self.assertFalse(missing, "NOTICE has no entry for " + ", ".join(missing))

    def test_every_entry_says_what_it_is_for_and_its_licence(self):
        lines = notice_section().splitlines()
        starts = [i for i, line in enumerate(lines) if line.startswith("https://")]
        self.assertGreaterEqual(len(starts), 10)
        for a, b in zip(starts, starts[1:] + [len(lines)]):
            entry = "\n".join(lines[a:b])
            for field in ("    used for: ", "    HF tag: ", "    licence files: "):
                self.assertIn(field, entry, lines[a])
            self.assertTrue(lines[a].startswith("https://huggingface.co/"), lines[a])

    def test_every_pinned_mac_download_is_named_with_its_revision(self):
        code = "".join((ROOT / "h3-multimodal-colab" / "scripts" / f).read_text(encoding="utf-8") for f in ("h3mac.py", "h3mac_audio.py"))
        code = code.replace(", H3,", ', "MiniMaxAI/MiniMax-H3",')
        pins = set(re.findall(r'"(%s)",\s*"(?:revision": ")?([0-9a-f]{40})"' % ID, code))
        self.assertGreaterEqual(len(pins), 8, pins)
        entries = {e.split("\n", 1)[0]: e for e in re.split(r"\n(?=https://)", notice_section())}
        for repo, revision in pins:
            self.assertIn("revision " + revision[:8], entries["https://huggingface.co/" + repo], repo)

    def test_names_the_licence_text_setup_shows(self):
        section = notice_section()
        self.assertIn(h3license.SHA256, section)
        self.assertIn(h3license.REVISION[:8], section)
        self.assertNotIn("](", section)  # plain links only, nothing that points at a copy

    OBLIGATIONS = {  # page: what it must name (licence sections and Acceptable Use Policy items)
        "NOTICE": ("does not license use inside", "sections I.3, V.4", "section IV.2", "section IV.1", "MiniMax H3 Works",
                   "sections III.1, V.2", "section V.5", "sections III.2, III.4", "section V.3", "item 12", "item 13"),
        "README.md": ("不在授權範圍內", "第 I.3、V.4 條", "第 IV.2 條", "第 IV.1 條", "MiniMax H3 Works", "第 III.1、V.2 條",
                      "第 V.5 條", "第 III.2、III.4 條", "第 V.3 條", "第 12 條", "第 13 條"),
        "INSTALL_FOR_AGENTS.md": ("worldwide except the EU, the UK, the Republic of Korea", "section V.4", "section IV.2",
                                  "section IV.1", "sections III.1, V.2", "section V.5", "sections III.2, III.4", "section V.3", "item 12", "item 13", "Colab and both local modes"),
        "h3-multimodal-colab/SKILL.md": ("全世界扣掉歐盟、英國、南韓、美國", "第 V.4 條", "第 IV.2 條", "第 IV.1 條", "第 III.1、V.2 條",
                                          "第 V.5 條", "第 III.2、III.4 條", "第 V.3 條", "第 12 條",
                                          "第 13 條", "Colab 和兩種本地版都一樣"),
    }

    def test_the_obligations_are_stated_with_a_link_to_the_pinned_text(self):
        for page, marks in self.OBLIGATIONS.items():
            text = (ROOT / page).read_text(encoding="utf-8")
            for mark in marks + (h3license.PAGE,):
                self.assertIn(mark, text, page)

    def test_no_licence_link_follows_a_moving_branch(self):
        for p in [*sources(), ROOT / "NOTICE"]:
            self.assertNotIn("MiniMax-H3/blob/main/" + "LICENSE", p.read_text(encoding="utf-8", errors="replace"), p)


if __name__ == "__main__":
    unittest.main()
