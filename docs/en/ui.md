# Local web UI (`h3mac.sh ui`)

[中文](../ui.md)　|　[MCP (for AI agents)](mcp.md)

Use MiniMax H3 on an Apple Silicon Mac from a browser: pick a job type, add your files, write the prompt and press
Generate. You see the progress, can cancel at any time, and play or re-run everything from the history. No manifest
to write and no terminal to watch.

![Desktop: the form on the left, the player and the history on the right](../img/en-desktop.png)

> The screenshots come from a test session with a stand-in engine. Everything on screen is ffmpeg test patterns and
> test images; there are no people in them.

## Start it

Run `setup` once as described in the [Mac install guide](../../localguide.md#mac-mlx) (Chinese). Then:

```sh
sh <skill>/scripts/h3mac.sh ui            # only this Mac can reach it: http://127.0.0.1:7865/
sh <skill>/scripts/h3mac.sh ui --open     # and open the browser
sh <skill>/scripts/h3mac.sh ui --lan      # also from your own phone (see "Open it on your phone")
```

`<skill>` is where the skill is installed, for example `~/.claude/skills/h3-multimodal-colab`. If port 7865 is taken
it uses the next free one and prints it. The UI uses the Python standard library only: nothing extra to install, and
the page loads nothing from other sites.

Ctrl-C closes the UI, but **a running job keeps going**; the next time the UI starts it picks the job up again, and
the history is still there.

## First use: the licence

<img src="../img/en-license.png" width="220" align="right" alt="The MiniMax H3 licence points shown on first use">

Before the first job the UI lists the key points of the MiniMax H3 Community License Agreement and its Acceptable Use
Policy (where it applies, no impersonation, label published output as AI-generated, no improving other models with
it, the duties when you pass it on or let others use it, commercial products show "MiniMax H3", and so on), with
a link to the full text; scroll down for all of them. Generating starts only after you tick the box and press
"Accept and start"; the server checks this too and refuses jobs until then.

The acceptance is saved in `~/.config/minimax-h3-mlx/license-accepted.json` (with the licence file's sha256).
`setup`, the UI, [MCP](mcp.md) and the engine share it: accept in one place and the others will not ask again. A new
licence version asks again. An install from before the licence step only had the terms printed and nobody accepted
(the record says existing-install): the UI asks once. A service that runs for a user who agreed sets
`H3MAC_ACCEPT_LICENSE=1` and is not asked.

<br clear="right">

## Seven job types

| In the UI | What it makes | Files |
|---|---|---|
| Text to video | A clip with sound from words alone | none |
| First/last frame | A clip from a first frame to a last frame | at least one of the two pictures |
| References | Pictures, clips and sounds as references (people, places, motion, voice) | 1–9, at least one picture or clip |
| Extend | Continues a clip and joins it to the original | one clip (or "Continue this clip" in the history) |
| Lip-sync | A clip lip-synced to a recording, which stays its sound (audio lock, drive_audio) | one recording, optional reference pictures |
| Voice line | A designed voice, or a voice reference saying new lines | 0–3 voice references |
| Picture | Text to image, or edit up to 8 pictures | 0–8 pictures |

Types this Mac is not set up for (for example the picture model is not downloaded yet) are marked with the reason,
so nothing fails after you press Generate.
With a [community model set](../../localguide.md#model-sets) (Chinese) installed, every form has a "Model" menu too; the history shows
which set made a clip, and running it again uses the same one.

Added files show as thumbnails. Tap a tag below the prompt (`@圖片1`, `@影片1`, `@音訊1`; `<Audio 1>` for voice
lines) to insert it. See [prompt-guide.md](../../h3-multimodal-colab/references/prompt-guide.md) (Chinese) for
prompts: describe videos fully in English, because a short prompt can make H3 burn captions into the picture. Write spoken
lines as `<d>[English] …</d>`: previews of 5 to 5.5 s from "Text to video", and up to 5.5 s from "First/last frame" with
only a first frame, make the sound from the whole prompt first and then leave those lines out of the picture's prompt, so
they do not come up as captions.

<img src="../img/en-phone-form.png" width="260" alt="A references form on a phone: three files and their tags">　<img src="../img/en-phone-consent.png" width="260" alt="Further down the same form: the estimate and the voice consent">

**Know how long it takes before you send it**: once the form is complete the UI asks `h3mac.sh plan` for the canvas,
frame count and time estimate on this Mac, and shows warnings or the reason this Mac cannot do it.

**Voice consent**: a lip-sync recording, voice references for a voice line, sound files among references or an
extend, and reference or extended videos that have sound (except clips made here) need a tick on "These voices and recordings are my own, or I have the person's consent" (AUP 13) before
sending. Once per job; the server checks it too.

## Progress, cancel, queue

<img src="../img/en-phone-running.png" width="300" align="right" alt="A running job on a phone: clock, step meter, cancel">

A running job gets a card: time so far, the estimate, and one segment per step.

- **Cancel** stops the engine and everything it started, so nothing is left holding memory.
- **Queue**: one job runs at a time; the rest wait in order and can be cancelled.
- If this Mac is busy with another batch (for example `h3mac.sh run` in a terminal), the UI says so and starts when
  that batch is done.
- On a phone, "New job" and "Jobs" are tabs at the bottom; the number on Jobs counts running and queued jobs.

<br clear="right">

## History, player, re-run

Finished jobs are in the history. Pick one to play it (video, audio or picture), then:

- **Download**
- **Run again, same seed** or **Run again, new seed**
- **Change and redo**: the form comes back with the prompt, settings and files
- **Continue this clip**: starts an Extend from it
- **Delete** (with its files)

Each job is a folder, `~/h3/ui/jobs/<job id>/`, with `manifest.json`, copies of its files in `inputs/`, results in
`out/` and the log `run.log`. Files are copied in when you send the job, so it can be re-run after the originals are
gone. Restarts and closing the UI lose nothing.

Jobs an AI agent sends through [MCP](mcp.md) show up here too, marked "from an agent"; the agent sees jobs sent from
the UI as well.

## Open it on your phone (`--lan`)

![On the Mac, "Phone" shows the QR code and the address (a documentation address in this screenshot)](../img/en-lan-qr.png)

```sh
sh <skill>/scripts/h3mac.sh ui --lan
```

The terminal prints a QR code and an address with an **access token**; on the Mac, "Phone" at the top right shows
the same QR code. With the phone on the same network, scan it and you are in. The token becomes a cookie in the
phone's browser and leaves the address bar.

- Devices without the token are refused. Every start of the UI makes a new token.
- The address is for **your own devices**. Before you let someone else use it, the [MiniMax H3 licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
  asks for: "a copy of this Agreement" for them (§III.1); "enforceable terms at least as protective as the use
  restrictions in this Section V and Exhibit A", and telling them those restrictions apply (§V.2); and, before you
  open it and for as long as it runs, "reasonable and proportionate technical and organizational safeguards" and "a
  reasonably accessible mechanism for reporting suspected violations" (§V.5). The UI has no reporting mechanism
  built in.
- Without `--lan` the UI listens on 127.0.0.1 only; other devices cannot reach it. `--host` with another address
  needs `--lan` too.

## Safety

- 127.0.0.1 by default; `--lan` needs the token (an HttpOnly, SameSite=Strict cookie).
- Answers only to its own address (against DNS rebinding); writes need a same-origin `Origin` and a JSON body
  (against forms posted from other sites). A connection closes after a request with a body, so a refused body never
  becomes the next request.
- Programs on this Mac need no token. If you put a reverse proxy in front, do the login there: every connection
  through it counts as this Mac's own.
- A strict Content-Security-Policy; nothing is loaded from elsewhere.
- Uploads take pictures, sound and video only, up to 2 GB a file; names are cleaned and stay inside the job folder.

## Troubleshooting

| You see | Do this |
|---|---|
| "This Mac is running another batch" | Something else is using `h3mac.sh run`; queued jobs start when it is done |
| "The uploaded file is gone" | Staged uploads are cleared after a day; choose the file again |
| A job type is marked unavailable | Follow its reason with `sh h3mac.sh setup`; `sh h3mac.sh caps` lists what this Mac makes |
| The phone cannot open it | Same Wi-Fi? The newest address `--lan` printed? Company or public Wi-Fi may block traffic between devices |
| A job ends as "interrupted" | The engine was stopped from outside (a restart, for example); use "Run again, same seed" |
