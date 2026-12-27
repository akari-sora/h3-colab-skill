# -*- coding: utf-8 -*-
"""`h3mac.sh mcp`: an MCP server on stdio, so Claude Code, Codex or any MCP client can drive H3 on this Mac.

Tools: caps, check, plan, run, status, cancel, results. caps / check / plan call h3mac.py's subcommands of the same
name; run / status / cancel / results go through h3jobs.Store, the same queue and history as the web UI (`h3mac.sh
ui` shows jobs an agent started here, and the other way round). A run returns a job id at once; status with
wait_seconds blocks (up to 50 s per call) until the job ends.

Both protocol eras: modern clients (2026-07-28: per-request _meta, server/discover) and clients that open with
`initialize` (2025-11-25 and earlier). Newline-delimited JSON-RPC on stdout; everything else goes to stderr
(fd 1 is pointed at stderr, so a stray print or child process cannot corrupt the stream). Standard library only.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3jobs  # noqa: E402
import h3license  # noqa: E402

NAME, VERSION = "h3mac", "0.1.0"
MODERN = ["2026-07-28"]
LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
META_VERSION = "io.modelcontextprotocol/protocolVersion"
WAIT_MAX = 50  # seconds; below Codex's default 60 s tool timeout
INSTRUCTIONS = (
    "MiniMax H3 on this Apple Silicon Mac (MLX): pictures, videos (text, first/last frame, Ref2VA references, "
    "extend, drive_audio lip-sync) and voice lines. Manifests follow the h3-multimodal-colab skill "
    "(references/manifest.md); file paths are absolute or relative to `manifest`. Flow: caps (what this Mac "
    "makes, and the model sets installed: \"model\" in a job picks one) -> plan (spec and time estimate; show the summary to the user) -> run (returns a job id; confirmed=true "
    "only after the user approved two or more videos) -> status with wait_seconds until the status is final -> "
    "results (absolute file paths). The first run needs the MiniMax H3 licence accepted: show the user the licence "
    "points the error lists and pass accept_license=true only after the user agrees. Voice references, reference "
    "audio, the sound of reference or extended videos and drive_audio recordings need voice_consent=true: only after the user confirms the voices are their own "
    "or used with the person's consent (AUP 13). One job runs at a time; the web UI (h3mac.sh ui) shows the same "
    "queue.")

PROFILE = {"type": "string", "enum": ["preview", "quality"], "default": "preview",
           "description": "preview (default): text clips of 5-10 s up to 720P take the two-step fast path, clips up to 5.5 s with "
                          "a first picture and no last one three steps, everything else four; the short recipes are lossy and make "
                          "another clip than four steps. quality: 8 DiT forwards"}
MANIFEST = {"type": "string", "description": "absolute path of a manifest.json (skill format)"}
JOBS = {"type": "array", "items": {"type": "object"},
        "description": "inline manifest jobs (skill format) instead of `manifest`; file paths must be absolute"}
JOB_ID = {"type": "string", "description": "the job id run returned"}
NOARGS = {"type": "object", "additionalProperties": False}
TOOLS = [
    {"name": "caps", "title": "What this Mac generates",
     "description": "Which job types and video modes this install makes (file checks only, under a second).",
     "inputSchema": NOARGS, "annotations": {"readOnlyHint": True}},
    {"name": "check", "title": "Check the install",
     "description": "Engine, weights, ffmpeg, free memory and disk; ok=false says what setup must fix.",
     "inputSchema": NOARGS, "annotations": {"readOnlyHint": True}},
    {"name": "plan", "title": "Plan a manifest",
     "description": "What run would do: canvas, frames, steps, time estimate, warnings and skip reasons per job, "
                    "and whether the user must confirm (two or more videos). Generates nothing.",
     "inputSchema": {"type": "object", "properties": {"manifest": MANIFEST, "jobs": JOBS, "profile": PROFILE},
                     "additionalProperties": False}, "annotations": {"readOnlyHint": True}},
    {"name": "run", "title": "Queue a generation",
     "description": "Queue a manifest; returns the job id at once (on a 24 GB Mac a 5 s 480P preview takes 2-15 minutes, a long "
                    "720P or quality clip up to about three hours; plan has the estimate). Inputs are copied into the job, so it can "
                    "be re-run later.",
     "inputSchema": {"type": "object", "properties": {
         "manifest": MANIFEST, "jobs": JOBS, "profile": PROFILE,
         "confirmed": {"type": "boolean", "default": False,
                       "description": "the user approved the plan summary (required for two or more videos)"},
         "accept_license": {"type": "boolean", "default": False,
                            "description": "the user read and accepted the MiniMax H3 licence points (first run)"},
         "voice_consent": {"type": "boolean", "default": False,
                           "description": "the user confirmed every voice / recording is theirs or used with consent"}},
         "additionalProperties": False}},
    {"name": "status", "title": "Job status",
     "description": "One job's status and progress (wait_seconds: block until it is final, at most 50 s per call), "
                    "or the 20 newest jobs without job_id.",
     "inputSchema": {"type": "object", "properties": {
         "job_id": JOB_ID, "wait_seconds": {"type": "number", "minimum": 0, "maximum": WAIT_MAX, "default": 0}},
         "additionalProperties": False}, "annotations": {"readOnlyHint": True}},
    {"name": "cancel", "title": "Cancel a job",
     "description": "Cancel a queued or running job; a running engine is stopped with everything it started.",
     "inputSchema": {"type": "object", "properties": {"job_id": JOB_ID}, "required": ["job_id"],
                     "additionalProperties": False}, "annotations": {"destructiveHint": True}},
    {"name": "results", "title": "Job results",
     "description": "results.json of a job and the absolute path of every file it made.",
     "inputSchema": {"type": "object", "properties": {"job_id": JOB_ID}, "required": ["job_id"],
                     "additionalProperties": False}, "annotations": {"readOnlyHint": True}},
]


class ToolError(Exception):
    """A tool execution error: reported to the model with isError, so it can fix its call."""


def voice_inputs(jobs, base=None, made_here=lambda path: False):
    """Jobs whose inputs may carry a person's voice: tts voices, audio files among ref inputs, drive_audio recordings,
    and reference or extended videos with sound (not those that an earlier job here made). An unreadable path counts."""
    audio, video = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus"}, {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
    ids, hits = {str(j.get("id")) for j in jobs}, []

    def speaks(v):
        v = str(v)
        if v.startswith("@") or v in ids or Path(v).suffix.lower() not in video:
            return Path(v).suffix.lower() in audio
        path = Path(base or ".") / Path(v).expanduser()
        return not made_here(path) and h3jobs.has_sound(path)
    for j in jobs:
        if j.get("drive_audio") or [v for v in j.get("voices") or [] if not str(v).startswith("@")]:
            hits.append(j.get("id"))
        elif any(speaks(v) for v in [*(j.get("inputs") or []), *([j["extend"]] if j.get("extend") else [])]):
            hits.append(j.get("id"))
    return hits


def summary(rec):
    keys = ("id", "status", "kind", "title", "source", "profile", "created", "started", "ended", "progress", "message",
            "waiting", "cancel_requested", "rerun_of")
    return {k: rec[k] for k in keys if rec.get(k) not in (None, "", [])}


class Server:
    def __init__(self, store=None, runner=None, out=None):
        self.store = store or h3jobs.Store(runner=runner)
        self.runner = self.store.runner
        self.out = out
        self.write_lock = threading.Lock()

    # ---------------------------------------------------------------- tools
    def subcommand(self, args, timeout=180):
        env = dict(os.environ, H3MAC_HOME=str(self.store.home))
        p = subprocess.run(self.runner + args, capture_output=True, text=True, timeout=timeout, env=env,
                           stdin=subprocess.DEVNULL)
        return p.returncode, p.stdout, p.stderr

    def manifest_jobs(self, a):
        """(jobs, base folder) from `manifest` or inline `jobs`."""
        if bool(a.get("manifest")) == bool(a.get("jobs")):
            raise ToolError("give either `manifest` (a path) or `jobs` (a list), not both and not neither")
        if a.get("jobs"):
            return a["jobs"], None
        path = Path(a["manifest"]).expanduser()
        if not path.is_absolute() or not path.is_file():
            raise ToolError(f"manifest must be an absolute path to an existing file: {a['manifest']}")
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ToolError(f"manifest is not valid JSON: {e}")
        jobs = m.get("jobs") or []
        if m.get("model"):  # the queue keeps the jobs only: what the manifest says for all of them goes along with each
            jobs = [j if "model" in j else dict(j, model=m["model"]) for j in jobs]
        return jobs, path.parent

    def tool_caps(self, a):
        code, out, err = self.subcommand(["caps"], timeout=60)
        if code != 0:
            raise ToolError((err or out)[-1500:])
        return json.loads(out)

    def tool_check(self, a):
        code, out, err = self.subcommand(["check"])
        return {"ok": code == 0, "lines": [x for x in (out + err).splitlines() if x.strip()][-40:]}

    def tool_plan(self, a):
        jobs, base = self.manifest_jobs(a)
        with tempfile.TemporaryDirectory(prefix="h3plan-") as tmp:
            if base is None:
                manifest = Path(tmp) / "manifest.json"
                manifest.write_text(json.dumps({"jobs": jobs}, ensure_ascii=False), encoding="utf-8")
            else:
                manifest = Path(a["manifest"]).expanduser()
            code, out, err = self.subcommand(["plan", str(manifest), "--profile", a.get("profile", "preview")])
        if code != 0:
            raise ToolError((err or out).strip()[-1500:])
        return json.loads(out)

    def tool_run(self, a):
        jobs, base = self.manifest_jobs(a)
        rec = h3license.standing(by="h3mac.py mcp")
        if rec is None or rec["via"] == "existing-install":  # nobody was asked: a yes is recorded, a job is not refused
            if a.get("accept_license"):  # like --accept-license: goes on when the record cannot be written
                h3license.accept("mcp", by="h3mac.py mcp", warn=lambda line: print(line, file=sys.stderr, flush=True))
            elif rec is None:
                raise ToolError("The MiniMax H3 licence has not been accepted on this Mac yet. Show the user these "
                                "points and the full text, ask whether they accept, and only then call run again with "
                                "accept_license=true:\n- " + "\n- ".join(h3license.points("en")) +
                                f"\nFull text: {h3license.PAGE}")
        voiced = voice_inputs(jobs, base, self.store.made_here)
        if voiced and not a.get("voice_consent"):
            raise ToolError(f"Jobs {voiced} use a person's voice (voice reference, reference audio, the sound of a "
                            "reference or extended video, or a drive_audio recording). Ask the user to confirm that each voice is their own or used with that "
                            "person's consent (MiniMax H3 AUP 13), then call run again with voice_consent=true.")
        videos = [j for j in jobs if j.get("type") == "video"]
        if len(videos) >= 2 and not a.get("confirmed"):
            raise ToolError(f"{len(videos)} videos: call plan, show its summary (sizes, seconds, time estimate) to the "
                            "user, and call run again with confirmed=true once they approve.")
        kind = jobs[0].get("type") if len(jobs) == 1 else "batch"
        consent = {"voice": True, "via": "mcp"} if voiced else None
        try:
            rec = self.store.submit(jobs, kind, a.get("profile", "preview"), base=base, source="mcp",
                                    confirmed=bool(a.get("confirmed")) or len(videos) < 2, consent=consent)
        except ValueError as e:
            raise ToolError(str(e))
        queued_before = sum(1 for r in self.store.list() if r.get("status") in ("queued", "running")) - 1
        return {"job_id": rec["id"], "status": rec["status"], "jobs": rec["jobs"], "ahead_in_queue": queued_before,
                "next": "status with job_id and wait_seconds=50 until the status is final, then results"}

    def tool_status(self, a):
        if not a.get("job_id"):
            return {"worker": self.store.is_worker or None, "jobs": [summary(r) for r in self.store.list()[:20]]}
        try:
            wait = min(max(float(a.get("wait_seconds") or 0), 0.0), WAIT_MAX)
            rec = self.store.wait_job(a["job_id"], wait) if wait else self.store.get(a["job_id"])
        except KeyError:
            raise ToolError(f"no job {a['job_id']} (status without job_id lists the jobs)")
        out = summary(rec)
        out["final"] = rec.get("status") in h3jobs.FINAL
        if out["final"]:
            out["files"] = self.store.results(rec["id"])["files"]
        return out

    def tool_cancel(self, a):
        try:
            return summary(self.store.cancel(a["job_id"]))
        except KeyError:
            raise ToolError(f"no job {a.get('job_id')}")

    def tool_results(self, a):
        try:
            return self.store.results(a["job_id"])
        except KeyError:
            raise ToolError(f"no job {a.get('job_id')}")

    def call(self, name, args):
        fn = getattr(self, f"tool_{name}", None)
        if fn is None or name not in {t["name"] for t in TOOLS}:
            raise LookupError(name)
        try:
            data = fn(args or {})
            return {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=1)}],
                    "structuredContent": data, "isError": False}
        except ToolError as e:
            return {"content": [{"type": "text", "text": str(e)}], "isError": True}
        except (subprocess.TimeoutExpired, OSError, ValueError) as e:
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}

    # ---------------------------------------------------------------- JSON-RPC
    def send(self, msg):
        data = (json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self.write_lock:
            self.out.write(data)
            self.out.flush()

    def handle(self, msg):
        """One request -> its response (None for notifications)."""
        mid, method = msg.get("id"), msg.get("method")
        params = msg.get("params") or {}
        if mid is None:  # notifications: initialized, cancelled, ... nothing to answer
            return None
        meta = params.get("_meta") or {}
        version = meta.get(META_VERSION)
        modern = version is not None
        if modern and version not in MODERN:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32022, "message": "Unsupported protocol version",
                                                           "data": {"supported": MODERN + LEGACY,
                                                                    "requested": version}}}

        def ok(result):
            if modern:
                result = dict(result, resultType="complete")
            return {"jsonrpc": "2.0", "id": mid, "result": result}

        if method == "initialize":
            asked = params.get("protocolVersion")
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": asked if asked in LEGACY else LEGACY[0], "capabilities": {"tools": {}},
                "serverInfo": {"name": NAME, "title": "MiniMax H3 on this Mac", "version": VERSION},
                "instructions": INSTRUCTIONS}}
        if method == "server/discover":
            return ok({"supportedVersions": MODERN + LEGACY, "capabilities": {"tools": {}},
                       "_meta": {"io.modelcontextprotocol/serverInfo": {"name": NAME, "version": VERSION}},
                       "instructions": INSTRUCTIONS})
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": TOOLS})
        if method == "tools/call":
            try:
                return ok(self.call(params.get("name"), params.get("arguments")))
            except LookupError:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602,
                                                               "message": f"Unknown tool: {params.get('name')}"}}
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def handle_line(self, line):
        try:
            msg = json.loads(line)
        except ValueError:
            self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        if not isinstance(msg, dict):
            self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}})
            return
        try:
            reply = self.handle(msg)
        except Exception as e:  # never let one request take the server down
            reply = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
        if reply is not None and "method" in msg:
            self.send(reply)

    def loop(self, inp):
        threads = []
        for raw in inp:
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
            if not line:
                continue
            t = threading.Thread(target=self.handle_line, args=(line,), daemon=True)  # status may wait 50 s
            t.start()
            threads.append(t)
            threads = [x for x in threads if x.is_alive()]
        for t in threads:
            t.join(WAIT_MAX + 5)


def serve():
    proto = os.fdopen(os.dup(1), "wb")    # the JSON-RPC stream
    os.dup2(2, 1)                          # anything else written to stdout lands on stderr
    sys.stdout = sys.stderr
    server = Server(out=proto)
    server.store.start_worker()            # runs the queue when no web UI does (and takes over when it quits)
    print(f"h3mac MCP server on stdio, store {server.store.root}", file=sys.stderr, flush=True)
    try:
        server.loop(sys.stdin.buffer)
    except KeyboardInterrupt:  # Ctrl-C, SIGTERM
        pass
    finally:
        server.store.stop()
    return 0


if __name__ == "__main__":
    sys.exit(serve())
