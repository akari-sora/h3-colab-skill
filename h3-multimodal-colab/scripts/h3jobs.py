# -*- coding: utf-8 -*-
"""The job layer under `h3mac.sh ui` and `h3mac.sh mcp`: a queue of h3mac.py runs, kept on disk.

    $H3MAC_HOME/ui/jobs/<id>/job.json       the record: kind, form (for re-run), status, progress, pids, results
    $H3MAC_HOME/ui/jobs/<id>/manifest.json  the manifest it runs; inputs/ beside it, h3mac.py writes out/
    $H3MAC_HOME/ui/jobs/<id>/run.log        what h3mac.py printed
    $H3MAC_HOME/ui/jobs/<id>/cancel         a cancel request (any process may write it)
    $H3MAC_HOME/ui/worker.lock              held (flock) by the one process that runs the queue

Every job is self-contained: its input files are copied into inputs/ when it is submitted, so it can be run again
later with the same settings. Several processes (the web UI, an MCP server per agent) can share one store: any of
them adds jobs (a new directory) or asks for a cancel (the cancel file); only the worker starts runs and writes
job.json after it was created. Runs go one at a time, which is also all a Mac does (h3mac.py's run.lock).

A run is `h3mac.py run` in a session of its own. The engine it starts has its own session too, so a cancel
signals every process group found below the run (not only the run's), waits for h3mac.py to stop the engine and
write results.json, then kills whatever is left. A run outlives the process that started it: a new worker
re-attaches by pid (checked against the command line) or settles the job from out/results.json.
Standard library only.
"""
import fcntl
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINAL = {"done", "partial", "error", "skipped", "cancelled", "interrupted"}
FILE_FIELDS = ("first", "last", "drive_audio")
LIST_FIELDS = ("inputs", "voices")
OUT_EXT = {".mp4", ".wav", ".png", ".jpg", ".webp", ".flac"}
BUSY_MARK = "已經有一批在跑"


def h3_home():
    return Path(os.environ.get("H3MAC_HOME", "~/h3")).expanduser()


def default_runner():
    """The command prefix that runs h3mac.py: H3UI_RUNNER (a JSON list, for tests) or this Python + h3mac.py."""
    env = os.environ.get("H3UI_RUNNER")
    if env:
        r = json.loads(env)
        if not (isinstance(r, list) and r and all(isinstance(x, str) for x in r)):
            raise ValueError("H3UI_RUNNER must be a JSON list of strings")
        return r
    return [sys.executable, "-I", str(HERE / "h3mac.py")]


def write_json(path, obj):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def new_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def safe_name(name, fallback="file"):
    """A file name that is safe on disk and in a manifest: letters, digits, CJK, . - _; no path."""
    name = Path(str(name)).name
    stem, suffix = os.path.splitext(name)
    stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._")[:60] or fallback
    suffix = re.sub(r"[^\w.]+", "", suffix)[:10].lower()
    return stem + suffix


# ---------------------------------------------------------------- processes
def process_table():
    """{pid: (ppid, pgid)} of every process (ps; no third-party module)."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid="], capture_output=True, text=True).stdout
    table = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            table[int(parts[0])] = (int(parts[1]), int(parts[2]))
    return table


def tree(pid, table=None):
    """{pid: pgid} of pid and everything below it."""
    table = process_table() if table is None else table
    kids = {}
    for p, (pp, _) in table.items():
        kids.setdefault(pp, []).append(p)
    found, todo = {}, [pid]
    while todo:
        p = todo.pop()
        if p in table and p not in found:
            found[p] = table[p][1]
            todo += kids.get(p, [])
    return found


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a zombie child of this process counts as gone
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True


def command_line(pid):
    return subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()


def kill_tree(pid, grace=45.0, step=0.25, is_alive=None):
    """Stop a run and everything below it, in whatever session or process group each part sits.

    SIGTERM to the run's own group first: h3mac.py then stops its engine (SIGTERM, then SIGKILL after 30 + 10 s)
    and writes results.json. Every group seen below the run meanwhile is remembered; after `grace` seconds, or as
    soon as the run is gone, those groups and pids still alive get SIGKILL. Returns the pids it found.
    is_alive: how to tell the run is still there (Popen.poll for a child of this process, so its exit code stays)."""
    is_alive = is_alive or (lambda: alive(pid))
    seen = tree(pid)
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    end = time.time() + grace
    while time.time() < end and is_alive():
        seen.update(tree(pid))
        time.sleep(step)
    table = process_table()
    left = {p: g for p, g in seen.items() if p in table and table[p][1] == g}  # same pid, same group: still ours
    for g in sorted(set(left.values())):
        try:
            os.killpg(g, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for p in left:
        try:
            os.kill(p, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return sorted(seen)


# ---------------------------------------------------------------- progress from h3mac.py's output
STEP = re.compile(r"step (\d+)/(\d+)")
START = re.compile(r"^▶ ([A-Za-z0-9_-]+)：.*?估計\s*(?:約\s*)?([\d.]+)\s*(秒|分鐘)")
DOING = re.compile(r"正在做：([A-Za-z0-9_-]+)（(.*)）\s*$")
FINISHED = re.compile(r"^(✅|❌|⏭️) ?([A-Za-z0-9_-]+)")


def tail_lines(path, size=16384):
    try:
        with open(path, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - size))
            return f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def short_title(text, limit=80):
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 1]
    if " " in cut[limit // 2:]:  # end on a word when there are words
        cut = cut[:cut.rindex(" ")]
    return cut.rstrip(" ,.;:，。、；：") + "…"


def parse_progress(lines):
    """What a run is doing now, from the lines h3mac.py prints: the job, its step, the estimate, the last line."""
    p = {"job": None, "step": None, "steps": None, "estimate_s": None, "line": "", "detail": "", "finished": []}
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        p["line"] = line[:200]
        m = START.match(line)
        if m:
            est = float(m.group(2)) * (60 if m.group(3) == "分鐘" else 1)
            p.update(job=m.group(1), step=None, steps=None, estimate_s=est, detail="")
            continue
        m = DOING.search(line)
        if m:
            p["job"], p["detail"] = m.group(1), m.group(2).strip()[:160]
            s = STEP.search(m.group(2))
            if s:
                p["step"], p["steps"] = int(s.group(1)), int(s.group(2))
            continue
        m = FINISHED.match(line)
        if m and m.group(2) not in p["finished"]:
            p["finished"].append(m.group(2))
    return p


# ---------------------------------------------------------------- the store
def ffmpeg():
    home = h3_home() / "bin" / "ffmpeg"
    return str(home) if home.is_file() else shutil.which("ffmpeg")


def has_sound(path):
    """The video has an audio track (which H3 then takes as a voice reference). Unreadable, or no ffmpeg: assume it has."""
    try:
        head = subprocess.run([ffmpeg() or "ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                              errors="replace", timeout=30, stdin=subprocess.DEVNULL).stderr
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return True
    return "Stream #" not in head or bool(re.search(r"Stream #[^\n]*Audio:", head))


class Store:
    def __init__(self, home=None, runner=None, grace=45.0, poll=0.5):
        self.home = Path(home) if home else h3_home()
        self.root = self.home / "ui"
        self.jobs_dir = self.root / "jobs"
        self.uploads = self.root / "uploads"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.runner = list(runner) if runner else default_runner()
        self.grace, self.poll = grace, poll
        self.is_worker = False
        self._cond = threading.Condition()
        self._version = 0
        self._stop = threading.Event()
        self._lock_file = None
        self._threads = []

    # -------- change notification (for the web UI's event stream and MCP's status wait)
    def bump(self):
        with self._cond:
            self._version += 1
            self._cond.notify_all()

    @property
    def version(self):
        return self._version

    def wait_change(self, version, timeout):
        with self._cond:
            self._cond.wait_for(lambda: self._version != version or self._stop.is_set(), timeout)
            return self._version

    # -------- reading
    def made_here(self, path):
        """The file is one that an earlier job of this store made (its voices were asked about then)."""
        try:
            parts = Path(path).resolve().relative_to(self.jobs_dir.resolve()).parts
        except (OSError, ValueError, RuntimeError):  # RuntimeError: a loop of links
            return False
        return len(parts) == 3 and parts[1] == "out"

    def job_dir(self, jid):
        if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{4}", str(jid)):
            raise KeyError(jid)
        return self.jobs_dir / jid

    def get(self, jid, live=True):
        rec = read_json(self.job_dir(jid) / "job.json")
        if not isinstance(rec, dict):
            raise KeyError(jid)
        if live:
            rec["cancel_requested"] = (self.job_dir(jid) / "cancel").exists()
        return rec

    def list(self):
        out = []
        for d in self.jobs_dir.iterdir() if self.jobs_dir.is_dir() else ():
            rec = read_json(d / "job.json")
            if isinstance(rec, dict) and rec.get("id") == d.name:
                rec["cancel_requested"] = (d / "cancel").exists()
                out.append(rec)
        return sorted(out, key=lambda r: (r.get("created", 0), r["id"]), reverse=True)

    def fingerprint(self):
        """Changes whenever any job.json or cancel file changes (other processes' writes included)."""
        h = []
        for d in self.jobs_dir.iterdir() if self.jobs_dir.is_dir() else ():
            for name in ("job.json", "cancel"):
                try:
                    st = (d / name).stat()
                    h.append((d.name, name, st.st_mtime_ns, st.st_size))
                except OSError:
                    pass
        return hash(tuple(sorted(h)))

    def results(self, jid):
        """results.json of the job, with the absolute path of every file it made."""
        rec, d = self.get(jid), self.job_dir(jid)
        res = read_json(d / "out" / "results.json", {}) or {}
        files = []
        for k, v in res.items():
            for key in ("file", "part_file"):
                if isinstance(v, dict) and v.get(key) and (d / "out" / v[key]).is_file():
                    files.append({"job": k, "file": v[key], "path": str(d / "out" / v[key]), "part": key == "part_file"})
        return {"id": jid, "status": rec.get("status"), "results": res, "files": files, "dir": str(d)}

    # -------- adding jobs
    def localize(self, jobs, base, dest):
        """Copy every input file the jobs name into dest/inputs/ and point the jobs at the copies.
        base: the folder relative paths are read from (None: only absolute paths). @id references stay."""
        jobs = json.loads(json.dumps(jobs))
        ids = {str(j.get("id")) for j in jobs}
        inputs = dest / "inputs"
        taken = set()

        def take(value):
            src = Path(str(value)).expanduser()
            if not src.is_absolute():
                if base is None:
                    raise ValueError(f"相對路徑要有 manifest 的位置才找得到：{value}")
                src = Path(base) / src
            if not src.is_file():
                raise ValueError(f"找不到輸入檔：{value}")
            name, n = safe_name(src.name), 1
            while name in taken:
                n += 1
                name = f"{Path(safe_name(src.name)).stem}-{n}{Path(src.name).suffix.lower()}"
            taken.add(name)
            inputs.mkdir(exist_ok=True)
            shutil.copyfile(src, inputs / name)
            return f"inputs/{name}"

        for j in jobs:
            for k in LIST_FIELDS:
                if j.get(k):
                    j[k] = [v if str(v).startswith("@") else take(v) for v in j[k]]
            for k in FILE_FIELDS:
                if j.get(k) and not str(j[k]).startswith("@"):
                    j[k] = take(j[k])
            ext = j.get("extend")
            if ext and not str(ext).startswith("@") and str(ext) not in ids:
                j["extend"] = take(ext)
        return jobs

    def validate(self, manifest):
        """The skill's own manifest checks (h3run.load_manifest), as a ValueError instead of an exit."""
        sys.path.insert(0, str(HERE))
        from h3run import load_manifest
        try:
            load_manifest(manifest)
        except SystemExit as e:
            raise ValueError(str(e.code))

    def submit(self, jobs, kind, profile="preview", form=None, base=None, source="ui", title=None,
               confirmed=True, consent=None, single=False, rerun_of=None):
        """Queue a manifest of jobs (paths absolute, or relative to `base`). Returns the record.
        single: one job named after the record, so its file is out/<record id>.<ext> (the web UI's forms)."""
        if profile not in ("preview", "quality"):
            raise ValueError("profile 只能是 preview 或 quality")
        if not jobs:
            raise ValueError("jobs 是空的")
        if single and len(jobs) != 1:
            raise ValueError("single 只用在一個 job 的 manifest")
        jid = new_id()
        while self.job_dir(jid).exists():
            time.sleep(0.01)
            jid = new_id()
        if single:
            jobs = [dict(jobs[0], id=jid)]
        d = self.job_dir(jid)
        tmp = Path(tempfile.mkdtemp(prefix=".new-", dir=self.jobs_dir))
        try:
            jobs = self.localize(jobs, base, tmp)
            write_json(tmp / "manifest.json", {"jobs": jobs})
            self.validate(tmp / "manifest.json")
            rec = {"id": jid, "kind": kind, "title": short_title(title or jobs[0].get("prompt", "")),
                   "source": source, "profile": profile, "confirmed": bool(confirmed), "created": time.time(),
                   "status": "queued", "jobs": [j["id"] for j in jobs], "single": bool(single), "form": form,
                   "consent": consent}
            if rerun_of:
                rec["rerun_of"] = rerun_of
            write_json(tmp / "job.json", rec)
            os.rename(tmp, d)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self.bump()
        return rec

    def rerun(self, jid, same_seed=True):
        """The same manifest, inputs and model set again, as a new job; same_seed pins each job's seed to the one used."""
        old, d = self.get(jid), self.job_dir(jid)
        m = read_json(d / "manifest.json")
        if not m:
            raise ValueError("這個工作沒有 manifest，不能重跑")
        res = read_json(d / "out" / "results.json", {}) or {}
        jobs = []
        for j in m["jobs"]:
            j = dict(j)
            made = res.get(j["id"]) or {}
            seed = made.get("seed")
            if made.get("model"):  # also where the job named none: the install's own choice may be another one by now
                j["model"] = made["model"]
            if same_seed and seed is not None:
                j["seed"] = seed
            elif not same_seed:
                j.pop("seed", None)
            jobs.append(j)
        return self.submit(jobs, old.get("kind"), old.get("profile", "preview"), form=old.get("form"), base=d,
                           source=old.get("source", "ui"), title=old.get("title"),
                           confirmed=old.get("confirmed", True), consent=old.get("consent"),
                           single=bool(old.get("single")), rerun_of=jid)

    def wait_job(self, jid, timeout):
        """Block until the job is final or `timeout` seconds pass; returns the record."""
        end = time.time() + max(0.0, float(timeout))
        while True:
            v = self.version
            rec = self.get(jid)
            left = end - time.time()
            if rec.get("status") in FINAL or left <= 0:
                return rec
            self.wait_change(v, min(left, self.poll * 2))

    def cancel(self, jid):
        """Ask for a cancel: a queued job never starts; a running one is stopped by the worker."""
        rec = self.get(jid)
        if rec.get("status") in FINAL:
            return rec
        (self.job_dir(jid) / "cancel").write_text(str(time.time()))
        self.bump()
        return self.get(jid)

    def delete(self, jid):
        rec = self.get(jid)
        if rec.get("status") not in FINAL:
            raise ValueError("還在排隊或執行中的工作不能刪；先取消")
        shutil.rmtree(self.job_dir(jid))
        self.bump()

    # -------- the worker
    def start_worker(self):
        """Run the queue in this process when no other process does; otherwise stand by to take over."""
        t = threading.Thread(target=self._standby, name="h3jobs-worker", daemon=True)
        t.start()
        self._threads.append(t)
        w = threading.Thread(target=self._watch, name="h3jobs-watch", daemon=True)
        w.start()
        self._threads.append(w)

    def stop(self):
        self._stop.set()
        self.bump()

    def _try_lock(self):
        f = open(self.root / "worker.lock", "a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
        self._lock_file = f
        return True

    def _standby(self):
        while not self._stop.is_set():
            if self._try_lock():
                self.is_worker = True
                self.bump()
                try:
                    self._work()
                finally:
                    self.is_worker = False
                    self._lock_file.close()
                return
            self._stop.wait(2.0)

    def _watch(self):
        """Other processes' changes (a job added by MCP, a cancel file) wake this process's waiters."""
        last = None
        while not self._stop.is_set():
            fp = self.fingerprint()
            if fp != last:
                last = fp
                self.bump()
            self._stop.wait(self.poll)

    def _save(self, rec):
        rec = {k: v for k, v in rec.items() if k != "cancel_requested"}
        write_json(self.job_dir(rec["id"]) / "job.json", rec)
        self.bump()

    def _work(self):
        for rec in self.list():  # runs a previous worker left behind
            if rec.get("status") == "running":
                self._attach(rec)
        while not self._stop.is_set():
            try:
                self._step()
            except Exception as e:  # one bad record must not stop the queue
                print(f"h3jobs: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                self._stop.wait(1.0)

    def _sweep_cancelled(self):
        """Queued jobs with a cancel request end now, not when the worker reaches them (only the worker writes
        job.json, so this runs in the worker: between jobs and while it watches a run)."""
        left = []
        for r in self.list():
            if r.get("status") != "queued":
                continue
            if r.get("cancel_requested"):
                r.update(status="cancelled", ended=time.time())
                self._save(r)
            else:
                left.append(r)
        return left

    def _step(self):
        queued = self._sweep_cancelled()
        if not queued:
            self._stop.wait(self.poll)
            return
        rec = queued[-1]  # oldest first
        if self._mac_busy():
            if not rec.get("waiting"):
                rec["waiting"] = "這台 Mac 正在跑另一批（不是這個介面送的），做完就開始"
                self._save(rec)
            self._stop.wait(2.0)
            return
        try:
            self._start(rec)
        except OSError as e:  # the runner could not start at all
            rec.update(status="error", ended=time.time(), message=f"h3mac.py 起不來：{e}")
            self._save(rec)

    def _mac_busy(self):
        """h3mac.py's run.lock is held by another batch (an agent's CLI run, for example)."""
        lock = self.home / "run.lock"
        if not lock.exists():
            return False
        with open(lock, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
        return False

    def _start(self, rec):
        d = self.job_dir(rec["id"])
        cmd = self.runner + ["run", str(d / "manifest.json"), "--profile", rec.get("profile", "preview")]
        if rec.get("confirmed", True):
            cmd.append("--confirmed")
        env = dict(os.environ, H3MAC_HOME=str(self.home), PYTHONUNBUFFERED="1")
        with open(d / "run.log", "ab") as log:
            log.write(f"$ {' '.join(cmd[-5:])}\n".encode())
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=d,
                                    env=env, start_new_session=True)
        rec.pop("waiting", None)
        rec.update(status="running", pid=proc.pid, started=time.time(), marker=str(d / "manifest.json"))
        self._save(rec)
        self._monitor(rec, proc)

    def _attach(self, rec):
        pid = rec.get("pid")
        if pid and alive(pid) and rec.get("marker", "\0") in command_line(pid):
            rec["reattached"] = time.time()
            self._save(rec)
            self._monitor(rec, None)
        else:
            self._settle(rec, None, gone=True)

    def _monitor(self, rec, proc):
        d, pid = self.job_dir(rec["id"]), rec["pid"]
        killer = None
        last = seen = None
        while True:
            running = proc.poll() is None if proc else alive(pid)
            if not running:
                break
            if self._stop.is_set() and killer is None:  # this process is quitting: the run goes on, a new worker attaches
                return
            if killer is None and (d / "cancel").exists():
                check = (lambda: proc.poll() is None) if proc else None
                killer = threading.Thread(target=kill_tree, args=(pid, self.grace), kwargs={"is_alive": check},
                                          daemon=True)
                killer.start()
                rec["cancel_sent"] = time.time()
                self._save(rec)
            if self.fingerprint() != seen:  # something changed elsewhere: a cancel for a queued job, say
                seen = self.fingerprint()
                self._sweep_cancelled()
            prog = parse_progress(tail_lines(d / "run.log"))
            if prog != last:
                last = prog
                rec["progress"] = prog
                self._save(rec)
            time.sleep(self.poll)
        if killer:
            killer.join()
        self._settle(rec, proc.returncode if proc else None)

    def _settle(self, rec, code, gone=False):
        d = self.job_dir(rec["id"])
        res = read_json(d / "out" / "results.json", {}) or {}
        lines = tail_lines(d / "run.log")
        rec["progress"] = parse_progress(lines)
        rec["returncode"] = code
        rec["ended"] = time.time()
        mine = [res.get(j) for j in rec.get("jobs", [])]
        states = [e.get("status") for e in mine if isinstance(e, dict)]
        if (d / "cancel").exists():
            status = "cancelled"
        elif not states and any(BUSY_MARK in line for line in lines[-5:]):
            rec.update(status="queued", waiting="這台 Mac 正在跑另一批，做完就開始")
            rec.pop("pid", None)
            self._save(rec)
            return
        elif states and all(s == "done" for s in states) and len(states) == len(mine):
            status = "done"
        elif "done" in states:
            status = "partial"
        elif states and all(s == "skipped" for s in states):
            status = "skipped"
        elif (gone and (not states or "running" in states)) or any(
                str(e.get("error", "")).startswith("中斷") for e in mine if isinstance(e, dict)):
            status = "interrupted"  # stopped from outside (pkill, a closed terminal) or died while nobody watched
        else:
            status = "error"
        rec["status"] = status
        reasons = [e.get("reason") or e.get("error") for e in mine if isinstance(e, dict) and e.get("status") != "done"]
        if status != "done":
            rec["message"] = next((r for r in reasons if r), None) or "\n".join(lines[-6:])[-800:]
        rec["result"] = res
        self._save(rec)
