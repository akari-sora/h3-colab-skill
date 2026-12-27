# MCP server (`h3mac.sh mcp`)

[中文](../mcp.md)　|　[Local web UI](ui.md)

Lets Claude Code, Codex or any MCP client use MiniMax H3 on this Apple Silicon Mac for pictures, videos and voice
lines: see what this Mac makes, estimate first, queue, wait for the result, cancel. It speaks stdio, uses the Python
standard library only, and opens no network port.

Jobs an agent sends and jobs from the [local web UI](ui.md) share **one queue and one history**: the UI shows the
agent's jobs (marked "from an agent") and can play, cancel or re-run them, and the agent sees the UI's jobs.

Run `setup` once as described in the [Mac install guide](../../localguide.md#mac-mlx) (Chinese). Below, replace
`<skill>` with the skill's full path, for example `/Users/you/.claude/skills/h3-multimodal-colab` (MCP settings do not
expand `~`).

## Claude Code

```sh
claude mcp add --transport stdio --scope user h3mac -- sh <skill>/scripts/h3mac.sh mcp
```

or in a project's `.mcp.json`:

```json
{
  "mcpServers": {
    "h3mac": {
      "command": "sh",
      "args": ["<skill>/scripts/h3mac.sh", "mcp"]
    }
  }
}
```

`claude mcp list` should show `h3mac`. On a Mac without uv, the first start downloads it (seconds to a minute); if
that times out, run `sh <skill>/scripts/h3mac.sh caps` once in a terminal, or start Claude Code with
`MCP_TIMEOUT=60000`.

## Codex

```sh
codex mcp add h3mac -- sh <skill>/scripts/h3mac.sh mcp
```

or in `~/.codex/config.toml`:

```toml
[mcp_servers.h3mac]
command = "sh"
args = ["<skill>/scripts/h3mac.sh", "mcp"]
startup_timeout_sec = 60   # the first start may download uv
tool_timeout_sec = 120     # status waits at most 50 s per call, below this
```

## Models somewhere else

The default is `~/h3`. If the engine and models live elsewhere, set `H3MAC_HOME`:

```sh
claude mcp add --transport stdio --scope user --env H3MAC_HOME=/Volumes/Work/h3 h3mac -- sh <skill>/scripts/h3mac.sh mcp
```

```toml
[mcp_servers.h3mac.env]
H3MAC_HOME = "/Volumes/Work/h3"
```

Start the web UI with the same `H3MAC_HOME` to see the same queue.

## Tools

| Tool | What it does | Changes anything |
|---|---|---|
| `caps` | Which job types and video modes this Mac makes, and the model sets it has (`models`; a job picks one with `model`) (file checks only, under a second) | no |
| `check` | Engine, weights, ffmpeg, free memory and disk; `ok=false` lists what setup must fix | no |
| `plan` | Per job: canvas, frames, steps, whether it is `quick`, the picture's own prompt (`picture_prompt`), time estimate, warnings, why this Mac would skip it, and whether the user must confirm. Generates nothing | no |
| `run` | Queues the work and returns a `job_id` at once (on a 24 GB Mac a 5 s 480P preview takes 2–15 minutes, a long 720P or `quality` clip up to about three hours; `plan` has the estimate) | yes |
| `status` | A job's status and progress; `wait_seconds` (up to 50) blocks until it ends; without `job_id`, the 20 newest jobs | no |
| `cancel` | Cancels a queued or running job; the engine stops with everything it started | yes |
| `results` | The job's `results.json` and the full path of every file it made | no |

`plan` and `run` take `manifest` (the full path of a manifest.json; file paths in it are relative to it) or `jobs`
(the job list itself, with full file paths), in the format of the skill's
[manifest.md](../../h3-multimodal-colab/references/manifest.md) (Chinese); `profile` is `preview` (default) or
`quality`. `run` copies the files into the job's folder, so the job can be re-run after the originals are gone.

## Flow

```text
caps → plan (show the summary to the user) → run → status(wait_seconds=50) … until final → results
```

`run` has three gates. A call that misses one returns `isError` with what to do; the agent asks the user and calls
again once the user agrees:

| Argument | When | What the agent does |
|---|---|---|
| `accept_license=true` | The first generation on this Mac (MiniMax H3 licence not accepted yet) | Shows the user the licence points and the link from the error, passes it only if the user accepts |
| `voice_consent=true` | Voice references, sound files among references, reference or extended videos with sound, or a drive_audio recording | Asks whether every voice is the user's own or used with that person's consent (AUP 13) |
| `confirmed=true` | Two or more videos at once | Calls `plan`, shows sizes, seconds and the time estimate, passes it once the user approves |

The licence acceptance (`~/.config/minimax-h3-mlx/license-accepted.json`) is shared with `setup`, the web UI and the engine: accepted in one place,
it no longer blocks the others.

One job runs at a time; jobs from several agents and the UI wait in order. When an agent's session ends, the queue
is picked up by a web UI that is still open or by the next MCP server that starts.

## Try it yourself

With the command line mode of the [MCP Inspector](https://github.com/modelcontextprotocol/inspector):

```sh
npx @modelcontextprotocol/inspector --cli sh <skill>/scripts/h3mac.sh mcp --method tools/list
npx @modelcontextprotocol/inspector --cli sh <skill>/scripts/h3mac.sh mcp --method tools/call --tool-name caps
```

## Protocol

- stdio, one JSON-RPC message per line; stdout carries protocol messages only, everything else goes to stderr.
- Supports 2026-07-28 (a version in every request's `_meta`, `server/discover`) and the older `initialize`
  handshake (2025-11-25, 2025-06-18, 2025-03-26, 2024-11-05). An unsupported version gets error -32022 with the
  supported list.
- Tool results carry both text (JSON) and `structuredContent`.
