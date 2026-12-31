# Install guide for AI agents

You were asked to install **h3-multimodal-colab**. Follow these steps in order.

## Step 1 — Tell the user first, and wait for "yes"

Before installing anything, explain in the user's language:

1. **What it does**: it lets you (the agent) generate pictures, talking videos, video extensions and voice
   lines with MiniMax H3 on **the user's own Google Colab GPU**. You write the prompts; Colab does the work;
   the files come back to this computer; the GPU is released afterwards.
2. **Subscription**: at least **Google AI Pro** (it includes Colab compute units). AI Plus is not enough.
3. **Cost**: L4 ≈ 1.5 units per hour (about an RTX 4060), G4 ≈ 11 units per hour (about an RTX Pro 6000).
   AI Pro gives about 400 units a month. Every start installs ComfyUI and downloads about 50–60 GB of models
   **on Colab** (3–5 minutes), not on this computer.
4. **What gets installed on this computer**: `uv`, Python 3.12 and Google's `google-colab-cli` 0.7.4
   (an isolated tool), plus this skill folder. Nothing else.
5. **Login**: once. You will show a Google sign-in link; the user signs in **with the AI Pro account**,
   clicks Allow and pastes the code back to you.
6. **Model licence** (Colab and both local modes): the H3 weights are under the
   [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE). Tell the user its key terms:
   - It grants rights only in its Applicable Territory: worldwide except the EU, the UK, the Republic of Korea and
     the USA. The weights and their outputs may not be used outside that territory (section V.4).
   - Content shared in public must be clearly disclosed as machine-generated (Acceptable Use Policy item 12).
   - No impersonating another person without their consent, authorization or a lawful right (item 13): for voice
     references, voice lines and lip sync, use only faces and voices the user has the right to use.
   - "MiniMax H3" on a commercial product (section IV.2); revenue above US$20 million (section IV.1): a
     commercial product or service that uses MiniMax H3 or the MiniMax H3 Works (Model Derivatives included)
     shows "MiniMax H3" prominently in its user interface. "You shall obtain a separate, prior written
     authorization from MiniMax by contacting api@minimax.io […] if your commercial products and services
     generate more than 20 million US dollars (or equivalent in other currencies) in yearly revenue."
   - People you give access to (sections III.1, V.2): before giving anyone access to the Works or to a product
     or service that includes them, bind each recipient or user to enforceable terms at least as protective as
     section V and Exhibit A, and tell them those restrictions apply. "You must provide a copy of this Agreement
     to all such Third Parties who receive the MiniMax H3 Works or use your products or services related
     thereto."
   - A product or service others generate with (section V.5): "If you provide or make available to any Third
     Party a product, service, or Hosted Service that permits the generation of Outputs using MiniMax H3 or any
     Model Derivative, you must, before making that product or service available and throughout its operation,
     implement, maintain, test, and periodically review reasonable and proportionate technical and
     organizational safeguards designed to prevent and mitigate access, uses, and Outputs that violate this
     Section V or Exhibit A". "You must not knowingly disable, materially weaken, or permit the circumvention of
     those safeguards. You must maintain a reasonably accessible mechanism for reporting suspected violations."
     After a good-faith report or actual knowledge of a violation, "you must promptly investigate and take
     reasonable steps within your control to stop or mitigate the violation".
   - Files you pass on (sections III.2, III.4): "You must cause any modified files to carry prominent notices
     stating that you have modified such files", and "All distributions to Third Parties (other than through
     Hosted Services) must be accompanied by a 'NOTICE' text file containing the following notice: 'MiniMax H3
     is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights
     Reserved.'"
   - No improving other models (section V.3): the Works and their Outputs may not be used to improve any other
     AI model (other than MiniMax H3 or its Model Derivatives).

Also ask: **Colab, or their own ComfyUI Desktop (local mode)?** Local needs ComfyUI Desktop already installed
and running (https://comfy.org/download), an NVIDIA GPU with 16 GB+ VRAM and about 50 GB of disk
(plus ffmpeg for video extensions). Nothing else: the skill posts its workflows straight to ComfyUI. In local mode
there is no colab-cli, no login and no compute units: still run Step 2 (it copies the skill), skip Step 3, and
follow `localguide.md` (`scripts/h3local.py check` -> `setup` -> `run`). No answer -> Colab.

On an **Apple Silicon Mac** (`uname -sm` prints `Darwin arm64`, 24 GB+ unified memory, ~300 GB free disk), local mode
is the MLX backend instead of ComfyUI, and it makes **reference video (pictures, videos and audio), extensions, text-to-video,
first/last-frame video, TTS voice lines, audio lock (a clip driven by a recording) and pictures (P-Image-OSS)**;
`h3mac.sh caps` lists what an install can make. Copy the
`h3-multimodal-colab` folder into the skills folder (Step 2 does that), skip Step 3, then run
`sh <skill>/scripts/h3mac.sh setup` (it installs uv, Python 3.12, the engine and ffmpeg under `~/h3` and downloads
about 191 GB, three Turbo LoRAs of 2 GB each among them, and converts a 19 GB W8A8 store for the fast path; the 4-bit voice-line
DiT, the Ref2VA W8A8 store and P-Image-OSS add about 60 GB, see `localguide.md`). Two of the LoRAs are optional: with
`H3MAC_PICTURE_TURBO=0` or `H3MAC_REF_TURBO=v0.1` set, `setup` leaves them out and those clips use the older recipe. On an existing
install, run `setup` once more after an update (after `setup`, `h3mac.sh slim` names 63 GB that only the conversion
reads and `slim --yes` deletes them; clips stay the same): it brings the engine up to date and fetches only what is new. Use `h3mac.sh`, not `python3`: a Mac without Xcode's command line tools has no working `python3`/`git`.
See the "Apple Silicon Mac" part of `localguide.md`. After setup the user can also work from a browser
(`sh <skill>/scripts/h3mac.sh ui`, see `docs/en/ui.md`), and you can be given the tools as an MCP server
(`sh <skill>/scripts/h3mac.sh mcp`, see `docs/en/mcp.md` for the Claude Code and Codex settings).

**How the licence step runs.** The first `setup` (local modes) or `h3run.py run` (Colab) prints the same terms and
the licence link. On a fresh install without a terminal it stops with exit code 65, starts no GPU and downloads
no model and no engine (`h3mac.sh` installs `uv` first if it is missing); after the user says yes, run it again with `--accept-license`. A service or CI job that runs it for a user
who already agreed sets `H3MAC_ACCEPT_LICENSE=1` (or `MINIMAX_H3_ACCEPT_LICENSE=1`). A local install that already has
weights is not stopped: setup prints the terms once and records "existing-install". The record (the sha256 of the
accepted text, how and when) is `~/.config/minimax-h3-mlx/license-accepted.json`, shared with the engine; later runs
do not ask again. Never add `--accept-license` or the variable on your own.

Only continue after the user agrees.

## Step 2 — Install

Clone (or download) `https://github.com/dseditor/h3-colab-skill`. On an Apple Silicon Mac (MLX) clone this fork's branch
instead, the repository above has no Mac backend: `git clone -b mac-mlx https://github.com/akari-sora/h3-colab-skill`
(without git, download that branch as a zip from GitHub). Then, in that folder:

- Windows (PowerShell): `powershell -ExecutionPolicy Bypass -File install\install.ps1`
- macOS / Linux: `bash install/install.sh`

Pass a folder as the first argument if your skills live somewhere unusual
(e.g. `install.ps1 -SkillsDir C:\path\to\skills`). By default it copies the skill into every agent
skills folder it finds: `~/.claude/skills`, `~/.codex/skills`, `~/.hermes/skills`, `~/.agents/skills`.

## Step 3 — Login (needs the user)

```
python <skill>/scripts/colab_login.py url
```
Give the printed link to the user. When they paste the code:
```
python <skill>/scripts/colab_login.py code <CODE>
python <skill>/scripts/h3run.py check
```
`check` prints the remaining compute units when everything works.

## Step 4 — First run

Read `<skill>/SKILL.md`. Make a tiny first batch (one 5-second 480P video on L4) so the user sees the
whole loop and the real time on their account before anything bigger. The first `h3run.py run` needs
`--accept-license`, only after the user agreed to the model licence in Step 1.
