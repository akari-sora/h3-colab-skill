# -*- coding: utf-8 -*-
"""`h3mac.sh ui`: the local web UI for MiniMax H3 on this Mac. Standard library only.

    sh h3mac.sh ui [--port N] [--open]   http://127.0.0.1:7865/ (this Mac only)
    sh h3mac.sh ui --lan                 also from your own phone on this network: a token in a QR code

Forms for every job type the skill makes (text, first/last frame, Ref2VA references, extend, drive_audio lip-sync,
voice lines, pictures), live progress, cancel, a queue and history kept on disk (h3jobs.Store, shared with the MCP
server), re-run with the same settings, and a player. Before the first job the MiniMax H3 licence must be accepted
(h3license, §V.2); voice references, reference audio and recordings need the user's consent (AUP 13).

Safety: the default binds 127.0.0.1. Every request must name this server in Host (no DNS rebinding); every write
needs a same-origin Origin and a JSON or raw-upload body (no cross-site form posts). With --lan, a client other than
this Mac must show the token (URL ?t= once, then an HttpOnly cookie); the QR code and the URL printed in the
terminal carry it. LAN mode is for your own devices: the licence asks that anyone else be bound to its terms first.
"""
import hmac
import json
import mimetypes
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))
import h3jobs  # noqa: E402
import h3license  # noqa: E402

STATIC = HERE.parent / "ui"
DEFAULT_PORT = 7865
MAX_UPLOAD = 2 * 1024 ** 3
COOKIE = "h3t"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic"}
AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
ASPECTS = {"16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "auto"}
SIZES = {"1K", "1.3K", "1.6K", "2K", "2.7K"}
TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
         ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".flac": "audio/flac", ".ogg": "audio/ogg",
         ".opus": "audio/ogg", ".aac": "audio/aac", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".webp": "image/webp", ".svg": "image/svg+xml", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8", ".json": "application/json"}
CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self'; script-src 'self'; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
KINDS = ("text", "frames", "ref", "extend", "drive", "tts", "image")


class Refuse(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


# ---------------------------------------------------------------- forms -> manifest jobs
def media_kind(path):
    s = Path(str(path)).suffix.lower()
    return "image" if s in IMAGE_EXT else "audio" if s in AUDIO_EXT else "video" if s in VIDEO_EXT else None


def seconds_of(v, default=5.0):
    try:
        s = float(v if v not in (None, "") else default)
    except (TypeError, ValueError):
        raise Refuse(400, "bad_seconds", "秒數要是 2–15 的數字")
    if not 2 <= s <= 15:
        raise Refuse(400, "bad_seconds", "秒數要在 2–15 之間")
    return s


def seed_of(v):
    if v in (None, ""):
        return None
    try:
        s = int(v)
    except (TypeError, ValueError):
        raise Refuse(400, "bad_seed", "seed 要是整數")
    if not 0 <= s < 2 ** 32:
        raise Refuse(400, "bad_seed", "seed 要在 0–4294967295 之間")
    return s


def build_job(kind, f, files, sounding=h3jobs.has_sound):
    """A manifest job from a form. files(field) -> [absolute paths] of the uploads named in that field;
    sounding(video) -> its sound may hold somebody's voice (H3 takes it along as a reference).
    Returns (job, needs_voice_consent)."""
    prompt = str(f.get("prompt") or "").strip()
    if not prompt:
        raise Refuse(400, "no_prompt", "要寫提示詞")
    if len(prompt) > 8000:
        raise Refuse(400, "long_prompt", "提示詞太長（上限 8000 字）")
    aspect = f.get("aspect") or ("auto" if kind in ("frames", "image") else "16:9")
    if aspect not in ASPECTS:
        raise Refuse(400, "bad_aspect", "比例不在選項裡")
    resolution = f.get("resolution") or "480P"
    if resolution not in ("480P", "720P"):
        raise Refuse(400, "bad_resolution", "解析度只能是 480P 或 720P")
    seed = seed_of(f.get("seed"))

    def need(field, kinds, lo, hi, label):
        paths = files(field)
        if not lo <= len(paths) <= hi:
            raise Refuse(400, "bad_files", f"{label}：要 {lo}–{hi} 個檔案" if hi > lo else f"{label}：要 {lo} 個檔案")
        for p in paths:
            if media_kind(p) not in kinds:
                raise Refuse(400, "bad_files", f"{label}：{Path(p).name} 不是可以用的檔案種類")
        return [str(p) for p in paths]

    voice = False
    if kind == "image":
        size = f.get("size") or "2K"
        if size not in SIZES:
            raise Refuse(400, "bad_size", "圖片大小不在選項裡")
        job = {"type": "image", "prompt": prompt, "size": size, "aspect": aspect}
        pics = need("inputs", {"image"}, 0, 8, "圖片")
        if pics:
            job["inputs"] = pics
    elif kind == "tts":
        job = {"type": "tts", "prompt": prompt}
        voices = need("voices", {"audio"}, 0, 3, "參考聲音")
        if voices:
            job["voices"] = voices
            voice = True
        if f.get("seconds") not in (None, ""):
            job["seconds"] = seconds_of(f.get("seconds"))
        if f.get("lead_in") is False:
            job["lead_in"] = False
    else:
        job = {"type": "video", "prompt": prompt, "aspect": aspect, "resolution": resolution}
        if kind == "text":
            job.update(mode="text", seconds=seconds_of(f.get("seconds")))
        elif kind == "frames":
            first, last = need("first", {"image"}, 0, 1, "首格"), need("last", {"image"}, 0, 1, "尾格")
            if not first and not last:
                raise Refuse(400, "bad_files", "首格、尾格至少要一張")
            job.update(mode="frames", seconds=seconds_of(f.get("seconds")))
            if first:
                job["first"] = first[0]
            if last:
                job["last"] = last[0]
        elif kind == "ref":
            refs = need("inputs", {"image", "video", "audio"}, 1, 9, "參考素材")
            if not any(media_kind(p) in ("image", "video") for p in refs):
                raise Refuse(400, "bad_files", "參考素材至少要一張圖或一支影片（聲音不能單獨當參考）")
            voice = any(media_kind(p) == "audio" or media_kind(p) == "video" and sounding(p) for p in refs)
            job.update(mode="ref", inputs=refs, seconds=seconds_of(f.get("seconds")))
        elif kind == "extend":
            src = need("extend", {"video"}, 1, 1, "要延伸的影片")
            refs = need("inputs", {"image", "audio"}, 0, 8, "參考素材")
            voice = any(media_kind(p) == "audio" for p in refs) or sounding(src[0])
            job.update(mode="ref", extend=src[0], seconds=seconds_of(f.get("seconds")))
            if refs:
                job["inputs"] = refs
        elif kind == "drive":
            rec = need("drive_audio", {"audio"}, 1, 1, "錄音")
            pics = need("inputs", {"image"}, 0, 8, "參考圖")
            job.update(mode="ref" if pics else "text", drive_audio=rec[0])
            if pics:
                job["inputs"] = pics
            voice = True
        else:
            raise Refuse(400, "bad_kind", f"不認得的工作種類：{kind}")
    if seed is not None:
        job["seed"] = seed
    if f.get("model"):  # the page sends one only where there is a choice; h3run.load_manifest checks the name
        job["model"] = str(f["model"])
    return job, voice


# ---------------------------------------------------------------- small helpers
def lan_address():
    """This Mac's address on the network the default route uses (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # TEST-NET-1: never routed, only picks the interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def qr_matrix(text):
    import qrcodegen
    q = qrcodegen.QrCode.encode_text(text, qrcodegen.QrCode.Ecc.MEDIUM)
    return [[q.get_module(x, y) for x in range(q.get_size())] for y in range(q.get_size())]


def qr_svg(text, border=4):
    m = qr_matrix(text)
    n = len(m) + 2 * border
    path = "".join(f"M{x + border},{y + border}h1v1h-1z" for y, row in enumerate(m) for x, d in enumerate(row) if d)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" shape-rendering="crispEdges">'
            f'<rect width="100%" height="100%" fill="#fff"/><path d="{path}" fill="#000"/></svg>')


def qr_terminal(text, border=2):
    """Black on white half-blocks with explicit colours, so it scans on dark and light terminals alike."""
    m = qr_matrix(text)
    n = len(m)
    get = lambda x, y: 0 <= x < n and 0 <= y < n and m[y][x]
    rows = []
    for y in range(-border, n + border, 2):
        line = "".join("█" if get(x, y) and get(x, y + 1) else "▀" if get(x, y) else "▄" if get(x, y + 1) else " "
                       for x in range(-border, n + border))
        rows.append("\x1b[30;47m" + line + "\x1b[0m")
    return "\n".join(rows)


# ---------------------------------------------------------------- the app (shared by every request thread)
class App:
    def __init__(self, store, lan=False, host=None, port=DEFAULT_PORT, token=None):
        """host: the address of this Mac that other devices use (LAN mode); None: the default network's."""
        self.store, self.lan, self.port = store, lan, port
        self.token = token or (secrets.token_urlsafe(18) if lan else None)
        self.lan_ip = (host or lan_address()).lower() if lan else None  # browsers send the name in lower case
        self.caps, self.caps_at = None, 0.0
        self.caps_lock = threading.Lock()
        self.store.uploads.mkdir(parents=True, exist_ok=True)
        self.clean_uploads()

    @property
    def lan_url(self):
        return f"http://{self.lan_ip}:{self.port}/?t={self.token}" if self.lan else None

    def allowed_hosts(self):
        hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"}
        if self.lan_ip:
            hosts.add(f"{self.lan_ip}:{self.port}")
        return hosts

    def clean_uploads(self, age=86400):
        for d in self.store.uploads.iterdir():
            try:
                if time.time() - d.stat().st_mtime > age:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass

    def get_caps(self, refresh=False):
        with self.caps_lock:
            if self.caps is None or refresh or time.time() - self.caps_at > 300:
                env = dict(os.environ, H3MAC_HOME=str(self.store.home))
                try:
                    p = subprocess.run(self.store.runner + ["caps"], capture_output=True, text=True, timeout=60,
                                       env=env, stdin=subprocess.DEVNULL)
                    self.caps = json.loads(p.stdout) if p.returncode == 0 else {"error": (p.stderr or p.stdout)[-600:]}
                except (OSError, ValueError, subprocess.TimeoutExpired) as e:
                    self.caps = {"error": f"{type(e).__name__}: {e}"}
                self.caps_at = time.time()
            return self.caps

    def upload_path(self, uid):
        if not re.fullmatch(r"[0-9a-f]{16}", str(uid)):
            raise Refuse(400, "bad_upload", "上傳的檔案代號不對")
        d = self.store.uploads / uid
        files = [p for p in d.iterdir() if p.is_file()] if d.is_dir() else []
        if not files:
            raise Refuse(400, "upload_gone", "上傳的檔案不見了，請重新選一次")
        return files[0]

    def history_path(self, ref):
        """{"job": id, "file": name}: a file an earlier job made (extend a clip from the history);
        {"job": id, "input": name}: one of its inputs (change the settings and redo)."""
        try:
            d = self.store.job_dir(ref.get("job"))
        except (KeyError, AttributeError):
            raise Refuse(400, "bad_history", "找不到那個工作")
        sub, name = ("inputs", ref.get("input")) if ref.get("input") else ("out", ref.get("file"))
        p = d / sub / Path(str(name)).name
        if p.name.startswith(".") or not p.is_file():
            raise Refuse(400, "bad_history", "那個工作的檔案不見了")
        return p

    def files_of(self, uploads):
        def files(field):
            out = []
            for item in uploads.get(field) or []:
                out.append(self.history_path(item) if isinstance(item, dict) else self.upload_path(item))
            return out
        return files

    def job_from_body(self, body):
        kind = body.get("kind")
        if kind not in KINDS:
            raise Refuse(400, "bad_kind", "不認得的工作種類")
        profile = body.get("profile") or "preview"
        if profile not in ("preview", "quality"):
            raise Refuse(400, "bad_profile", "profile 只能是 preview 或 quality")
        form = body.get("form") or {}
        job, voice = build_job(kind, form, self.files_of(body.get("uploads") or {}),
                               lambda p: not self.store.made_here(p) and h3jobs.has_sound(p))
        return kind, profile, form, job, voice

    def submit(self, body):
        need_license()
        kind, profile, form, job, voice = self.job_from_body(body)
        if voice and body.get("consent") is not True:
            raise Refuse(403, "consent_required", "用到別人的聲音或錄音前，要先確認是你自己的、或已取得本人同意")
        consent = {"voice": True, "at": time.time(), "via": "ui"} if voice else None
        uploads = body.get("uploads") or {}
        names = {k: [((v.get("file") or v.get("input")) if isinstance(v, dict) else self.upload_path(v).name)
                     for v in vs] for k, vs in uploads.items()}
        try:
            rec = self.store.submit([job], kind, profile, form=dict(form, files=names, uploads=uploads),
                                    source="ui", consent=consent, single=True)
        except ValueError as e:
            raise Refuse(400, "bad_job", str(e))
        for vs in uploads.values():  # copied into the job: the staged uploads can go
            for v in vs:
                if isinstance(v, str):
                    shutil.rmtree(self.store.uploads / v, ignore_errors=True)
        return rec

    def plan(self, body):
        """What run would do with this form (estimate, warnings, skip reason): h3mac.py plan on a temp manifest."""
        kind, profile, form, job, voice = self.job_from_body(body)
        job["id"] = "preview"
        with tempfile.TemporaryDirectory(prefix="h3uiplan-") as tmp:
            m = Path(tmp) / "manifest.json"
            m.write_text(json.dumps({"jobs": [job]}, ensure_ascii=False), encoding="utf-8")
            env = dict(os.environ, H3MAC_HOME=str(self.store.home))
            p = subprocess.run(self.store.runner + ["plan", str(m), "--profile", profile], capture_output=True,
                               text=True, timeout=120, env=env, stdin=subprocess.DEVNULL)
        if p.returncode != 0:
            raise Refuse(400, "bad_job", (p.stderr or p.stdout).strip()[-800:])
        out = json.loads(p.stdout)
        out["voice"] = voice
        return out


def need_license():
    if h3license.standing(by="h3mac.py ui") is None:
        raise Refuse(403, "license_required", "第一次使用要先同意 MiniMax H3 授權")


def license_state():
    """What the page shows about the model licence. The record and what counts as accepted are h3license's (the one
    record setup, this UI, the MCP server and the engine share). An existing-install record means nobody was asked:
    here somebody can be, so the page shows the terms until they accept; jobs are not refused for it."""
    rec = h3license.standing(by="h3mac.py ui")
    return {"accepted": rec is not None and rec["via"] != "existing-install", "license": h3license.NAME, "url": h3license.PAGE, "sha256": h3license.SHA256,
            "record": {k: rec.get(k) for k in ("accepted_at", "via")} if rec else None,
            "points": {lang: h3license.points(lang) for lang in ("zh-TW", "en")}}


def compact(rec, store):
    keys = ("id", "kind", "title", "status", "source", "profile", "created", "started", "ended", "waiting", "message",
            "cancel_requested", "rerun_of", "progress", "jobs")
    out = {k: rec.get(k) for k in keys if rec.get(k) not in (None, "", [])}
    if out.get("message"):
        out["message"] = out["message"][-400:]
    res = rec.get("result") or {}
    files = []
    for jid in rec.get("jobs") or []:
        e = res.get(jid) or {}
        if e.get("status") == "done" and e.get("file"):
            files.append({"job": jid, "file": e["file"], "seed": e.get("seed"), "seconds_used": e.get("seconds_used"),
                          "warning": e.get("warning")})
    if files:
        out["files"] = files
    return out


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "h3mac-ui"
    protocol_version = "HTTP/1.1"
    app = None  # set by serve()

    def log_message(self, fmt, *args):  # quiet: one line per request only for errors
        pass

    # -------- guards
    def is_loopback(self):
        return self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def guard(self, write=False):
        app = self.app
        host = (self.headers.get("Host") or "").lower()
        if host not in app.allowed_hosts():
            raise Refuse(421, "bad_host", "這個伺服器只回應自己的位址")
        if not self.is_loopback():  # whatever address it listens on; without --lan there is no token to give
            got = self.cookies().get(COOKIE) or self.headers.get("X-H3-Token") or ""
            if not app.token or not hmac.compare_digest(got.encode(), app.token.encode()):
                raise Refuse(401, "token_required", "需要通行碼：在 Mac 的終端機掃 QR code 或用它印出的網址")
        if write:
            origin = self.headers.get("Origin")
            if origin is None or urllib.parse.urlsplit(origin).netloc.lower() not in app.allowed_hosts():
                raise Refuse(403, "bad_origin", "只接受這個頁面送出的要求")

    def cookies(self):
        out = {}
        for part in (self.headers.get("Cookie") or "").split(";"):
            if "=" in part:
                k, v = part.strip().split("=", 1)
                out[k] = v
        return out

    # -------- responses
    def headers_common(self, ctype, length=None, cache="no-store"):
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)

    def send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.headers_common("application/json; charset=utf-8", len(data))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_refuse(self, r):
        if r.status == 401 and self.path.split("?")[0] in ("/", "/index.html"):
            page = (f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'>"
                    f"<title>MiniMax H3</title><body style='font:16px -apple-system,sans-serif;padding:24px'>"
                    f"<h1>MiniMax H3</h1><p>{r.message}</p>").encode("utf-8")
            self.send_response(401)
            self.headers_common("text/html; charset=utf-8", len(page))
            self.end_headers()
            self.wfile.write(page)
            return
        self.send_json({"error": r.code, "message": r.message}, r.status)

    def send_file(self, path, cache="no-store"):
        size = path.stat().st_size
        ctype = TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        start, end, status = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
            if m and (m.group(1) or m.group(2)):
                if m.group(1):
                    start = int(m.group(1))
                    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
                else:
                    start, end = max(0, size - int(m.group(2))), size - 1
                status = 206
            if not m or start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(status)
        self.headers_common(ctype, end - start + 1, cache)
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 16, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def read_json(self):
        if not (self.headers.get("Content-Type") or "").startswith("application/json"):
            raise Refuse(415, "json_only", "要用 application/json")
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1 << 20:
            raise Refuse(413, "too_large", "要求太大")
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            raise Refuse(400, "bad_json", "JSON 格式不對")
        if not isinstance(body, dict):
            raise Refuse(400, "bad_json", "要是 JSON 物件")
        return body

    # -------- dispatch
    def end_headers(self):
        if self.close_connection:
            self.send_header("Connection", "close")
        super().end_headers()

    def handle_any(self, write):
        # One request with a body per connection: a refused body stays unread, and on a connection that stays open its
        # bytes would be taken as the next request, with a Host and an Origin of the sender's choice.
        if write or self.headers.get("Transfer-Encoding") or self.headers.get("Content-Length") not in (None, "0"):
            self.close_connection = True
        try:
            if self.command == "GET" and self.path.startswith("/?") and self.app.lan:
                q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                t = (q.get("t") or [""])[0]
                if t and hmac.compare_digest(t.encode(), self.app.token.encode()):
                    host = (self.headers.get("Host") or "").lower()
                    if host not in self.app.allowed_hosts():
                        raise Refuse(421, "bad_host", "這個伺服器只回應自己的位址")
                    self.send_response(303)  # token -> cookie, and out of the address bar
                    self.send_header("Set-Cookie", f"{COOKIE}={self.app.token}; HttpOnly; SameSite=Strict; Path=/; "
                                                   "Max-Age=2592000")
                    self.send_header("Location", "/")
                    self.send_header("Content-Length", "0")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.end_headers()
                    return
            self.guard(write)
            self.route()
        except Refuse as r:
            self.send_refuse(r)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # keep the server up; say what broke
            try:
                self.send_json({"error": "server", "message": f"{type(e).__name__}: {e}"}, 500)
            except OSError:
                pass

    def do_GET(self):
        self.handle_any(False)

    def do_HEAD(self):
        self.handle_any(False)

    def do_POST(self):
        self.handle_any(True)

    def do_PUT(self):
        self.handle_any(True)

    def do_DELETE(self):
        self.handle_any(True)

    def route(self):
        app, store = self.app, self.app.store
        url = urllib.parse.urlsplit(self.path)
        path, q = url.path, urllib.parse.parse_qs(url.query)
        cmd = self.command
        if cmd in ("GET", "HEAD"):
            if path in ("/", "/index.html"):
                return self.send_file(STATIC / "index.html")
            m = re.fullmatch(r"/static/([a-z0-9_-]+\.(?:js|css|svg|png))", path)
            if m and (STATIC / m.group(1)).is_file():
                return self.send_file(STATIC / m.group(1), cache="no-cache")
            if path == "/api/state":
                lic = license_state()
                return self.send_json({"license": lic, "caps": app.get_caps(), "worker": store.is_worker,
                                       "mac_busy": store._mac_busy(), "lan": app.lan,
                                       "lan_url": app.lan_url if self.is_loopback() else None,
                                       "version": store.version})
            if path == "/api/jobs":
                return self.send_json({"version": store.version, "jobs": [compact(r, store) for r in store.list()[:200]]})
            m = re.fullmatch(r"/api/jobs/([0-9-a-f]+)", path)
            if m:
                try:
                    rec = store.get(m.group(1))
                except KeyError:
                    raise Refuse(404, "no_job", "找不到這個工作")
                d = store.job_dir(rec["id"])
                rec["log_tail"] = h3jobs.tail_lines(d / "run.log", 6000)[-60:]
                rec["manifest"] = h3jobs.read_json(d / "manifest.json")
                return self.send_json(rec)
            if path == "/api/events":
                return self.events()
            if path == "/api/qr.svg":
                if not (app.lan and self.is_loopback()):
                    raise Refuse(404, "no_qr", "只有區網模式、在這台 Mac 上才看得到 QR code")
                data = qr_svg(app.lan_url).encode()
                self.send_response(200)
                self.headers_common("image/svg+xml", len(data))
                self.end_headers()
                return self.wfile.write(data)
            m = re.fullmatch(r"/files/([0-9a-f-]+)/(out|inputs)/([^/]+)", path)
            if m:
                try:
                    d = store.job_dir(m.group(1))
                except KeyError:
                    raise Refuse(404, "no_file", "找不到檔案")
                p = d / m.group(2) / urllib.parse.unquote(m.group(3))
                if p.name.startswith(".") or not p.is_file() or p.parent != d / m.group(2):
                    raise Refuse(404, "no_file", "找不到檔案")
                return self.send_file(p, cache="private, max-age=3600")
            m = re.fullmatch(r"/thumb/([0-9a-f-]+)/([^/]+)\.jpg", path)
            if m:
                return self.thumb(m.group(1), urllib.parse.unquote(m.group(2)))
            raise Refuse(404, "not_found", "沒有這一頁")
        if cmd == "PUT" and path == "/api/uploads":
            return self.upload((q.get("name") or ["file"])[0])
        if cmd == "POST":
            if path == "/api/license/accept":
                self.read_json()
                try:
                    h3license.accept("ui", by="h3mac.py ui")
                except OSError as e:
                    raise Refuse(500, "license_record", f"同意紀錄寫不進 {h3license.record_path()}（{type(e).__name__}）。"
                                 f"把 {h3license.RECORD_ENV} 設成可以寫的檔案路徑，再重開介面")
                return self.send_json(license_state())
            if path == "/api/jobs":
                return self.send_json(app.submit(self.read_json()), 201)
            if path == "/api/plan":
                return self.send_json(app.plan(self.read_json()))
            if path == "/api/caps/refresh":
                self.read_json()
                return self.send_json(app.get_caps(refresh=True))
            m = re.fullmatch(r"/api/jobs/([0-9a-f-]+)/(cancel|rerun)", path)
            if m:
                body = self.read_json()
                try:
                    if m.group(2) == "cancel":
                        return self.send_json(store.cancel(m.group(1)))
                    need_license()
                    return self.send_json(store.rerun(m.group(1), same_seed=body.get("same_seed", True)), 201)
                except KeyError:
                    raise Refuse(404, "no_job", "找不到這個工作")
                except ValueError as e:
                    raise Refuse(400, "bad_job", str(e))
        if cmd == "DELETE":
            m = re.fullmatch(r"/api/jobs/([0-9a-f-]+)", path)
            if m:
                try:
                    store.delete(m.group(1))
                except KeyError:
                    raise Refuse(404, "no_job", "找不到這個工作")
                except ValueError as e:
                    raise Refuse(409, "busy", str(e))
                return self.send_json({"deleted": m.group(1)})
        raise Refuse(404, "not_found", "沒有這個操作")

    def upload(self, name):
        n = self.headers.get("Content-Length")
        if n is None or not n.isdigit():
            raise Refuse(411, "length_required", "上傳要有 Content-Length")
        n = int(n)
        if n > MAX_UPLOAD:
            raise Refuse(413, "too_large", "檔案太大（上限 2 GB）")
        safe = h3jobs.safe_name(name)
        kind = media_kind(safe)
        if kind is None:
            raise Refuse(415, "bad_type", "只收圖片、聲音或影片檔")
        uid = secrets.token_hex(8)
        d = self.app.store.uploads / uid
        d.mkdir(parents=True)
        left = n
        try:
            with open(d / safe, "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        raise Refuse(400, "short_upload", "上傳中斷了")
                    f.write(chunk)
                    left -= len(chunk)
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        self.send_json({"upload": uid, "name": safe, "size": n, "media": kind}, 201)

    def thumb(self, jid, name):
        try:
            d = self.app.store.job_dir(jid)
        except KeyError:
            raise Refuse(404, "no_file", "找不到檔案")
        src = d / "out" / Path(name).name
        if not src.is_file():
            raise Refuse(404, "no_file", "找不到檔案")
        dst = d / f".thumb-{src.name}.jpg"
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            ff = h3jobs.ffmpeg()
            if not ff or media_kind(src) not in ("image", "video"):
                raise Refuse(404, "no_thumb", "沒有縮圖")
            tmp = dst.with_name(f".thumb-{secrets.token_hex(4)}.tmp.jpg")  # two requests may build it at once
            r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(src), "-frames:v", "1", "-vf",
                                "scale=320:320:force_original_aspect_ratio=decrease", "-q:v", "4", str(tmp)],
                               capture_output=True, timeout=30)
            if r.returncode != 0 or not tmp.is_file():
                tmp.unlink(missing_ok=True)
                raise Refuse(404, "no_thumb", "沒有縮圖")
            os.replace(tmp, dst)
        self.send_file(dst, cache="private, max-age=3600")

    def events(self):
        """Server-sent events: the job list whenever it changes (at most twice a second), a ping every 15 s."""
        store = self.app.store
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.close_connection = True
        self.end_headers()
        seen, last_ping = None, time.time()
        try:
            while True:
                v = store.version
                if v != seen:
                    seen = v
                    data = json.dumps({"version": v, "jobs": [compact(r, store) for r in store.list()[:200]],
                                       "mac_busy": store._mac_busy()}, ensure_ascii=False)
                    self.wfile.write(f"event: jobs\ndata: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.5)
                if time.time() - last_ping > 15:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    last_ping = time.time()
                store.wait_change(seen, 15)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


class Server(ThreadingHTTPServer):
    daemon_threads = True


def make_server(app, host, port):
    handler = type("BoundHandler", (Handler,), {"app": app})
    last = None
    for p in ([port] if port else range(DEFAULT_PORT, DEFAULT_PORT + 20)):
        try:
            srv = Server((host, p), handler)
            app.port = srv.server_address[1]
            return srv
        except OSError as e:
            last = e
    raise SystemExit(f"h3mac ui: 沒有可用的埠（{last}）")


def serve(host=None, port=0, lan=False, open_browser=False, store=None, ready=None):
    if host not in (None, "", "127.0.0.1", "localhost") and not lan:
        raise SystemExit(f"h3mac ui: --host {host} 會讓別的裝置連得到，要一起加 --lan（其他裝置要通行碼）")
    store = store or h3jobs.Store()
    app = App(store, lan=lan, host=None if host in ("", "0", "0.0.0.0", "localhost") else host)
    bind = host or ("0.0.0.0" if lan else "127.0.0.1")
    srv = make_server(app, bind, port)
    store.start_worker()
    local = f"http://127.0.0.1:{app.port}/"
    print(f"MiniMax H3 本機介面：{local}", flush=True)
    if lan:
        print("\n用自己的手機掃這個 QR code（和這台 Mac 同一個網路）：", flush=True)
        print(qr_terminal(app.lan_url), flush=True)
        print(f"{app.lan_url}\n這個網址含通行碼，只給你自己的裝置用；讓別人用之前，先看 MiniMax H3 授權第 III.1、V.2、V.5 條"
              f"（給對方授權全文、讓對方受條款約束、做好防護和舉報管道）。",
              flush=True)
    else:
        print("只有這台 Mac 連得到；要用手機開：sh h3mac.sh ui --lan", flush=True)
    print("Ctrl-C 關掉介面（正在跑的工作會繼續，下次開介面會接上）", flush=True)
    if open_browser:
        webbrowser.open(local)
    if ready:
        ready(app, srv)
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        store.stop()
        srv.server_close()
    return 0
