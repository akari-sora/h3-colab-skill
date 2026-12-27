# -*- coding: utf-8 -*-
"""End-to-end test of `h3mac.py ui` in real browsers against the fake runner (no engine, no GPU).

    PLAYWRIGHT_BROWSERS_PATH=<dir> uv run --no-project --python 3.12 \
        --with playwright==1.66.1 --with zxing-cpp==3.2.2 --with pillow==13.0.0 python tests/e2e_ui.py [--shots DIR]

    (first time: the same uv line with `playwright install chromium-headless-shell webkit` instead of the script)

Desktop: Chromium at 1180 px. Phone: WebKit (Safari's engine) at 390 px with touch. At each width: the licence gate
(refused by the server before acceptance), every job type through its form (uploads, @ tags, voice consent, the
estimate), the player (Range requests), re-run with the same seed, extend from the history, cancel (the engine in
its own session is gone and run.lock is free), and a server restart with a running job (history kept, the run
re-attached). Then LAN mode: refused without the token, the QR code decodes to the address with the token, the token
becomes a cookie. --shots DIR also writes the documentation screenshots (synthetic media only, a documentation IP).
Dev-only dependencies: playwright, zxing-cpp and pillow (QR decoding; OpenCV's reader misses about one valid code in
sixty, and the token is random).
"""
import argparse
import fcntl
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE = ROOT / "tests" / "fake_h3mac"
H3MAC = ROOT / "h3-multimodal-colab" / "scripts" / "h3mac.py"
sys.path.insert(0, str(FAKE))
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import make_media  # noqa: E402

from playwright.sync_api import sync_playwright  # noqa: E402

MEDIA = make_media.make(Path(tempfile.mkdtemp(prefix="h3media-")))
RUNNER = [sys.executable, "-I", str(FAKE / "fake_h3mac.py")]
FINAL = {"done", "partial", "error", "skipped", "cancelled", "interrupted"}
PROMPTS = {
    "text": "A red fox trots through fresh snow at dawn, soft golden light, slow tracking shot at ground level, "
            "breath clouds in the cold air, quiet wind and crunching snow.",
    "frames": "The camera slowly pulls back from a lighthouse at sunset as waves roll in, warm light turning to "
              "deep teal, gulls calling, steady wide framing.",
    "ref": "subject_definitions:\n<Subject 1> is the glowing spiral sculpture from @圖片1.\n@影片1 is the camera "
           "motion reference. @音訊1 is the ambient hum.\nsummary:\nThe sculpture turns slowly in a dark gallery.",
    "extend": "The fox stops at the edge of a frozen stream, looks across, then leaps over; the camera follows at the "
              "same height, snow dust in the low sun.",
    "drive": "A paper-cut puppet theatre stage from @圖片1; the puppet sings along to @音訊1, warm stage lights, "
             "slow push-in.",
    "tts": "A calm adult woman narrator, warm and unhurried: <d>[Mandarin] 今天的風有點大，出門記得帶外套。</d>",
    "image": "A paper lantern festival over a river at dusk, warm lights reflected on the water, wide shot, "
             "painterly texture.",
}
FILES = {  # kind -> [(field, [media files])]
    "text": [], "frames": [("first", ["pic.png"]), ("last", ["last.png"])],
    "ref": [("inputs", ["ref.png", "ref.mp4", "voice.wav"])], "drive": [("drive_audio", ["voice.wav"]), ("inputs", ["ref.png"])],
    "tts": [("voices", ["voice.wav"])], "image": [("inputs", ["pic.png"])],
}
CONSENT = {"ref", "drive", "tts"}
RESULTS = []


def check(cond, what):
    RESULTS.append((bool(cond), what))
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    return cond


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class UIServer:
    def __init__(self, home, port, lan=False, step="0.08", sets=""):
        self.home, self.port, self.lan = home, port, lan
        env = dict(os.environ, H3MAC_HOME=str(home), H3UI_RUNNER=json.dumps(RUNNER), FAKE_H3_MEDIA=str(MEDIA),
                   FAKE_H3_STEP=step, FAKE_H3_SETS=sets, MINIMAX_H3_LICENSE_RECORD=str(Path(home) / "license-accepted.json"),
                   H3MAC_ACCEPT_LICENSE="", MINIMAX_H3_ACCEPT_LICENSE="")
        cmd = [sys.executable, "-I", str(H3MAC), "ui", "--port", str(port)] + (["--lan"] if lan else [])
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)
        self.out, self.lan_url = [], None
        end = time.time() + 20
        while time.time() < end:
            line = self.p.stdout.readline()
            if not line:
                break
            self.out.append(line)
            m = re.search(r"(http://[\d.]+:\d+/\?t=[\w-]+)", line)
            if m:
                self.lan_url = m.group(1)
            if "Ctrl-C" in line:
                break
        self.base = f"http://127.0.0.1:{port}/"

    def stop(self):
        self.p.send_signal(signal.SIGINT)
        try:
            self.p.wait(10)
        except subprocess.TimeoutExpired:
            self.p.kill()


def api(page, base, path):
    return page.request.get(base + path.lstrip("/")).json()


def wait_final(page, base, jid, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        r = api(page, base, f"api/jobs/{jid}")
        if r.get("status") in FINAL:
            return r
        time.sleep(0.15)
    return api(page, base, f"api/jobs/{jid}")


def lock_free(home):
    with open(Path(home) / "run.lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(f, fcntl.LOCK_UN)
        return True


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def no_overflow(page):
    return page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")


class Session:
    def __init__(self, p, browser_name, width, height, phone, shots=None, locale="zh-TW"):
        self.name, self.width, self.phone, self.shots = browser_name, width, phone, shots
        self.home = Path(tempfile.mkdtemp(prefix="h3ui-e2e-"))
        self.port = free_port()
        self.server = UIServer(self.home, self.port)
        self.browser = getattr(p, browser_name).launch()
        opts = {"viewport": {"width": width, "height": height}, "locale": locale}
        if phone:
            opts.update(has_touch=True, is_mobile=True, device_scale_factor=3)
        else:
            opts.update(device_scale_factor=2)
        self.ctx = self.browser.new_context(**opts)
        self.page = self.ctx.new_page()
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        # WebKit's headless media controls log their missing icons ("Button failed to load"): not page script
        self.page.on("console", lambda m: self.errors.append(f"{m.text} {m.location.get('url', '')}")
                     if m.type == "error" and not m.text.startswith("Button failed to load") else None)
        self.tag = f"[{browser_name} {width}px]"

    @property
    def base(self):
        return self.server.base

    def view(self, v):
        if self.phone:
            self.page.click(f".tabbar button[data-view={v}]")

    def accept_license(self):
        pg = self.page
        pg.goto(self.base)
        pg.wait_for_selector("#license-dialog[open]")
        check(True, f"{self.tag} licence dialog shows on first visit")
        check(pg.evaluate("document.querySelector('#license-dialog').scrollTop") == 0,
              f"{self.tag} the licence dialog opens at its title, with the first terms in view")
        r = pg.request.post(self.base + "api/jobs", data=json.dumps({"kind": "text", "form": {"prompt": "x"}}),
                            headers={"Content-Type": "application/json", "Origin": self.base.rstrip("/")})
        check(r.status == 403 and r.json()["error"] == "license_required", f"{self.tag} server refuses a job before the licence is accepted")
        check(pg.is_disabled("#license-accept"), f"{self.tag} accept button stays off until the box is ticked")
        for _ in range(3):  # Chromium closes a dialog on the second Esc without asking the page
            pg.keyboard.press("Escape")
            pg.wait_for_timeout(100)
        check(pg.evaluate("document.querySelector('#license-dialog').open"), f"{self.tag} Esc does not get past the terms")
        pg.check("#license-ok")
        pg.keyboard.press("Escape")
        pg.keyboard.press("Escape")
        pg.wait_for_selector("#license-dialog[open]")
        check(pg.is_checked("#license-ok") == pg.is_enabled("#license-accept"), f"{self.tag} box and button agree after Esc")
        pg.check("#license-ok")
        pg.click("#license-accept")
        pg.wait_for_selector("#license-dialog:not([open])", state="attached")
        rec = json.loads((self.home / "license-accepted.json").read_text())
        check(rec["via"] == "ui" and len(rec["sha256"]) == 64, f"{self.tag} acceptance recorded (via ui, licence sha256)")
        # an install from before the licence step: setup recorded it without asking anyone, so the page asks once
        (self.home / "license-accepted.json").write_text(json.dumps(dict(rec, via="existing-install")))
        pg.reload()
        pg.wait_for_selector("#license-dialog[open]")
        check(True, f"{self.tag} an existing install is asked too")
        said = []
        pg.once("dialog", lambda d: (said.append(d.message), d.accept()))
        pg.route("**/api/license/accept", lambda r: r.fulfill(
            status=500, content_type="application/json", body='{"error": "license_record", "message": "MINIMAX_H3_LICENSE_RECORD"}'))
        pg.check("#license-ok")
        pg.click("#license-accept")
        pg.wait_for_selector("#license-dialog:not([open])", state="attached")
        wait_final(pg, self.base, self.submit_kind("text"))
        check(len(said) == 1 and "MINIMAX_H3_LICENSE_RECORD" in said[0],
              f"{self.tag} an acceptance that cannot be saved says so and does not lock an existing install")
        pg.unroute("**/api/license/accept")
        self.errors = [e for e in self.errors if "/api/license/accept" not in e]  # the 500 this check made
        pg.reload()
        pg.wait_for_selector("#license-dialog[open]")
        pg.check("#license-ok")
        pg.click("#license-accept")
        pg.wait_for_selector("#license-dialog:not([open])", state="attached")
        pg.reload()
        pg.wait_for_selector("#submit")
        pg.wait_for_function("() => document.querySelector('#license-link').getAttribute('href') !== '#'")
        check(json.loads((self.home / "license-accepted.json").read_text())["via"] == "ui"
              and not pg.evaluate("document.querySelector('#license-dialog').open"), f"{self.tag} and only once")

    def open_job(self, jid):
        self.page.click(f".history button[data-job='{jid}']")
        self.page.wait_for_function("id => S.detail && S.detail.id === id", arg=jid)  # not the job shown before

    def typing_during_an_upload(self):
        pg, held = self.page, []
        self.view("compose")
        pg.click("#kinds button[data-kind=frames]")
        pg.route("**/api/uploads?*", lambda r: held.append(r))
        pg.set_input_files("input[data-field=first]", [str(MEDIA / "pic.png")])
        pg.click("#prompt")
        pg.keyboard.type("A red fox ")
        while not held:
            pg.wait_for_timeout(50)
        held[0].continue_()
        pg.wait_for_function("() => files('first')[0].uid && !document.querySelector('.files .bar')")
        pg.keyboard.type("in the snow")
        check(pg.input_value("#prompt") == "A red fox in the snow", f"{self.tag} an upload that ends does not interrupt typing")
        pg.unroute("**/api/uploads?*")
        pg.click("[data-files=first] .files button")
        pg.fill("#prompt", "")

    def submit_kind(self, kind, prompt=None, files=None, consent=None, shot=None):
        pg = self.page
        self.view("compose")
        pg.click(f"#kinds button[data-kind={kind}]")
        for field, names in (files if files is not None else FILES.get(kind, [])):
            pg.set_input_files(f"input[data-field={field}]", [str(MEDIA / n) for n in names])
        pg.fill("#prompt", prompt or PROMPTS[kind])
        pg.wait_for_function("() => !document.querySelector('.files .bar')", timeout=15000)
        if consent if consent is not None else kind in CONSENT:
            check(pg.is_visible("#consent-box") and pg.is_disabled("#submit"),
                  f"{self.tag} {kind}: voice consent asked and the button waits for it")
            r = pg.request.post(self.base + "api/jobs", data=json.dumps(self.form_body(kind)),
                                headers={"Content-Type": "application/json", "Origin": self.base.rstrip("/")})
            check(r.status == 403 and r.json()["error"] == "consent_required", f"{self.tag} {kind}: server refuses it without consent")
            pg.check("#consent")
        pg.wait_for_selector("#plan .est", timeout=15000)
        check(no_overflow(pg), f"{self.tag} {kind}: form fits the width (no sideways scroll)")
        if shot:
            pg.screenshot(path=shot, full_page=False)
        with pg.expect_response(lambda r: r.url.endswith("/api/jobs") and r.request.method == "POST") as info:
            pg.click("#submit")
        rec = info.value.json()
        check(info.value.status == 201, f"{self.tag} {kind}: queued as {rec.get('id')}")
        return rec["id"]

    def time_on_another_chip(self):
        """The estimate says when nobody measured this Mac's chip, and says nothing when somebody did."""
        pg, url, note = self.page, "**/api/plan", re.compile("24 GB (的 )?M6")
        self.view("compose")
        pg.click("#kinds button[data-kind=text]")
        for measured in (False, True):
            pg.route(url, lambda r: r.fulfill(json=dict(r.fetch().json(), estimate_measured=measured)))
            with pg.expect_response(lambda r: r.url.endswith("/api/plan")):
                pg.fill("#prompt", f"{PROMPTS['text']} {measured}")
            pg.wait_for_selector("#plan .est", timeout=15000)
            check((pg.locator("#plan p", has_text=note).count() == 0) == measured, f"{self.tag} estimate, chip measured {measured}: the note")
            pg.unroute(url)
        pg.fill("#prompt", "")

    def sound_of_a_video(self):
        """A reference video with sound asks for the voice consent as soon as the server has looked at it; a picture does not."""
        pg, box = self.page, "document.querySelector('#consent-box').hidden"
        self.view("compose")
        pg.click("#kinds button[data-kind=ref]")
        while pg.locator("[data-files=inputs] .files button").count():
            pg.click("[data-files=inputs] .files li:first-child button")
        pg.fill("#prompt", PROMPTS["ref"])
        pg.set_input_files("input[data-field=inputs]", [str(MEDIA / "ref.png")])
        pg.wait_for_selector("#plan .est", timeout=15000)
        check(pg.evaluate(box) and pg.is_enabled("#submit"), f"{self.tag} a reference picture needs no voice consent")
        pg.set_input_files("input[data-field=inputs]", [str(MEDIA / "ref.mp4")])
        pg.wait_for_function(f"() => !{box}", timeout=15000)
        check(pg.is_disabled("#submit"), f"{self.tag} a reference video with sound: voice consent asked and the button waits for it")
        pg.click("[data-files=inputs] .files li:nth-child(2) button")
        pg.wait_for_function(f"() => {box}", timeout=15000)
        check(pg.is_enabled("#submit"), f"{self.tag} and no longer once the video is removed")
        pg.click("[data-files=inputs] .files button")
        pg.fill("#prompt", "")

    def files_changed_while_sending(self):
        """A file added while a job is being sent stays, a removed one does not come back, and the form can be sent again."""
        pg = self.page
        names = "() => files('inputs').map(x => x.name)"
        for moment, url in (("the job is sent", "**/api/jobs"), ("its copies are read", "**/api/jobs/*")):
            held, seen = [], len(api(pg, self.base, "api/jobs")["jobs"])
            self.view("compose")
            pg.click("#kinds button[data-kind=image]")
            while pg.locator("[data-files=inputs] .files button").count():
                pg.click("[data-files=inputs] .files li:first-child button")
            pg.set_input_files("input[data-field=inputs]", [str(MEDIA / "pic.png"), str(MEDIA / "last.png")])
            pg.fill("#prompt", PROMPTS["image"])
            pg.wait_for_function("() => files('inputs').length === 2 && files('inputs').every(x => x.uid)")
            pg.wait_for_function("() => !document.querySelector('#submit').disabled")
            method = "POST" if url.endswith("jobs") else "GET"
            pg.route(url, lambda r: held.append(r) if r.request.method == method and not held else r.continue_())
            pg.click("#submit")
            while not held:
                pg.wait_for_timeout(50)
            pg.click("[data-files=inputs] .files li:first-child button")
            pg.set_input_files("input[data-field=inputs]", [str(MEDIA / "ref.png")])
            pg.wait_for_function("() => files('inputs').length === 2 && files('inputs')[1].uid")
            held[0].continue_()
            pg.wait_for_function("() => files('inputs')[0].ref")
            pg.unroute(url)
            check(pg.evaluate(names) == ["last.png", "ref.png"] and not pg.evaluate("() => files('inputs')[1].ref"),
                  f"{self.tag} files changed while {moment}: the added one stays, the removed one does not come back")
            again = self.submit_kind("image", files=[])
            r = wait_final(pg, self.base, again)
            m = json.loads((self.home / "ui" / "jobs" / again / "manifest.json").read_text())["jobs"][0]
            check(r["status"] == "done" and len(m["inputs"]) == 2 and len(api(pg, self.base, "api/jobs")["jobs"]) == seen + 2,
                  f"{self.tag} and that form can be sent again with both files")

    def choose_a_model(self):
        """One set: no menu. More: the menu decides what the form may make and what the job runs on; the history says it."""
        pg = self.page
        self.view("compose")
        pg.click("#kinds button[data-kind=text]")
        check(pg.locator("#model").count() == 0, f"{self.tag} no model menu with only the official model")
        self.server.stop()
        self.server = UIServer(self.home, self.port, sets="v3,-half")
        pg.reload()
        pg.wait_for_selector("#model")
        self.errors = [e for e in self.errors if "ERR_CONNECTION_REFUSED" not in e and "Could not connect" not in e]
        check(pg.input_value("#model") == "official" and pg.locator("#model option").count() == 3, f"{self.tag} model menu: the official model is chosen")
        pg.fill("#prompt", PROMPTS["text"])
        pg.select_option("#model", "half")
        check(pg.is_disabled("#submit") and "half is not whole" in pg.inner_text("#kind-note") and pg.input_value("#prompt") == PROMPTS["text"],
              f"{self.tag} a set that is not whole: the reason, no sending, the prompt stays")
        pg.select_option("#model", "v3")
        pg.click("#kinds button[data-kind=tts]")
        check(pg.input_value("#model") == "v3" and no_overflow(pg), f"{self.tag} the choice holds for every kind of job")
        jid = self.submit_kind("text")
        r = wait_final(pg, self.base, jid)
        model = lambda j: json.loads((self.home / "ui" / "jobs" / j / "manifest.json").read_text())["jobs"][0].get("model")  # noqa: E731
        check(r["status"] == "done" and model(jid) == "v3", f"{self.tag} the job names the chosen set")
        self.view("work")
        self.open_job(jid)
        pg.wait_for_selector("#viewer .facts")
        check("v3" in pg.inner_text("#viewer .facts"), f"{self.tag} the history says which set made it")
        with pg.expect_response(lambda r: "/rerun" in r.url) as info:
            pg.click("#viewer [data-act=rerun-new]")
        check(wait_final(pg, self.base, info.value.json()["id"])["status"] == "done" and model(info.value.json()["id"]) == "v3", f"{self.tag} a re-run keeps the set")
        self.view("compose")
        pg.select_option("#model", "official")
        self.view("work")
        self.open_job(jid)
        pg.click("#viewer [data-act=edit]")
        check(pg.input_value("#model") == "v3", f"{self.tag} 'change and redo' brings the set back")

    def rerun_without_a_record(self):
        pg, record = self.page, self.home / "license-accepted.json"
        self.view("work")
        self.open_job(self.ids["text"])
        pg.wait_for_selector("#viewer [data-act=rerun-same]")
        before = len(api(pg, self.base, "api/jobs")["jobs"])
        record.unlink()
        pg.click("#viewer [data-act=rerun-same]")
        pg.wait_for_selector("#license-dialog[open]")
        self.errors = [e for e in self.errors if "/rerun" not in e]  # the 403 this check made
        check(len(api(pg, self.base, "api/jobs")["jobs"]) == before, f"{self.tag} a re-run without a licence record opens the terms")
        pg.check("#license-ok")
        pg.click("#license-accept")
        pg.wait_for_selector("#license-dialog:not([open])", state="attached")
        with pg.expect_response(lambda r: "/rerun" in r.url) as info:
            pg.click("#viewer [data-act=rerun-same]")
        check(info.value.status == 201 and json.loads(record.read_text())["via"] == "ui"
              and wait_final(pg, self.base, info.value.json()["id"])["status"] == "done",
              f"{self.tag} and it runs once the terms are accepted")

    def form_body(self, kind):
        return self.page.evaluate("() => body()")

    def all_kinds(self):
        ids = {}
        for kind in ("text", "frames", "ref", "drive", "tts", "image"):
            ids[kind] = self.submit_kind(kind)
            r = wait_final(self.page, self.base, ids[kind])
            res = (r.get("result") or {}).get(ids[kind], {})
            check(r["status"] == "done" and res.get("file"), f"{self.tag} {kind}: done, out/{res.get('file')}")
            m = json.loads((self.home / "ui" / "jobs" / ids[kind] / "manifest.json").read_text())["jobs"][0]
            want = {"text": ("video", "text"), "frames": ("video", "frames"), "ref": ("video", "ref"),
                    "drive": ("video", "ref"), "tts": ("tts", None), "image": ("image", None)}[kind]
            check((m["type"], m.get("mode")) == want, f"{self.tag} {kind}: manifest job is {want}")
        self.ids = ids
        # the drive job's recording and the tts voice are in the manifest as copied inputs
        m = json.loads((self.home / "ui" / "jobs" / ids["drive"] / "manifest.json").read_text())["jobs"][0]
        check(m["drive_audio"].startswith("inputs/") and m["inputs"][0].startswith("inputs/"), f"{self.tag} drive: recording and picture copied into the job")
        return ids

    def player_and_actions(self):
        pg, ids = self.page, self.ids
        self.view("work")
        pg.click(f".history button[data-job='{ids['text']}']")
        pg.wait_for_selector("#viewer video")
        ok = pg.wait_for_function("() => { const v = document.querySelector('#viewer video'); return v && v.readyState >= 1 && v.duration > 2.5; }", timeout=15000)
        check(ok, f"{self.tag} player loads the clip (duration {pg.evaluate('document.querySelector(\"#viewer video\").duration'):.2f} s)")
        f = api(pg, self.base, f"api/jobs/{ids['text']}")["result"][ids["text"]]["file"]
        r = pg.request.get(self.base + f"files/{ids['text']}/out/{f}", headers={"Range": "bytes=100-199"})
        check(r.status == 206 and len(r.body()) == 100 and r.headers["content-range"].startswith("bytes 100-199/"),
              f"{self.tag} files answer Range requests (206, {len(r.body())} bytes)")
        check(no_overflow(pg), f"{self.tag} viewer fits the width")
        check("null" not in pg.inner_text("#viewer"), f"{self.tag} viewer shows no stray 'null'")
        seed = api(pg, self.base, f"api/jobs/{ids['text']}")["result"][ids["text"]]["seed"]
        with pg.expect_response(lambda r: "/rerun" in r.url) as info:
            pg.click("#viewer [data-act=rerun-same]")
        again = info.value.json()["id"]
        r = wait_final(pg, self.base, again)
        check(r["status"] == "done" and r["result"][again]["seed"] == seed, f"{self.tag} re-run with the same settings: same seed {seed}")
        # extend the fox clip from the history
        self.open_job(ids["text"])
        pg.wait_for_selector("#viewer [data-act=extend]")
        pg.click("#viewer [data-act=extend]")
        check(pg.get_attribute("#kinds button[data-kind=extend]", "aria-selected") == "true", f"{self.tag} 'continue this clip' opens the extend form")
        jid = self.submit_kind("extend", files=[])
        r = wait_final(pg, self.base, jid)
        res = r["result"][jid]
        check(r["status"] == "done" and res.get("part_file"), f"{self.tag} extend: done, joined clip + {res.get('part_file')}")
        m = json.loads((self.home / "ui" / "jobs" / jid / "manifest.json").read_text())["jobs"][0]
        check(m.get("extend", "").startswith("inputs/"), f"{self.tag} extend: source clip copied from the history")
        # change and redo: the form comes back with the old inputs
        self.view("work")
        self.open_job(self.ids["frames"])
        pg.wait_for_selector("#viewer [data-act=edit]")
        pg.click("#viewer [data-act=edit]")
        names = pg.eval_on_selector_all("[data-files=first] .files .name, [data-files=last] .files .name", "ns => ns.map(n => n.textContent)")
        check(names == ["pic.png", "last.png"] and pg.input_value("#prompt") == PROMPTS["frames"],
              f"{self.tag} 'change and redo' refills prompt and pictures")

    def cancel_and_restart(self):
        pg = self.page
        jid = self.submit_kind("text", prompt=PROMPTS["text"] + " SLOW")
        self.view("work")
        pg.wait_for_selector(f".running[data-job='{jid}'] .meter i.now", timeout=15000)
        check(True, f"{self.tag} running card shows the step meter")
        behind = self.submit_kind("image", prompt=PROMPTS["image"], files=[])
        self.view("work")
        pg.wait_for_selector(f".queued[data-job='{behind}']")
        check(pg.is_hidden("#busy-note"), f"{self.tag} our own run does not show the 'another batch' note")
        check(no_overflow(pg), f"{self.tag} running card and queue fit the width")
        pg.click(f".queued[data-job='{behind}'] [data-act=cancel]")
        check(wait_final(pg, self.base, behind)["status"] == "cancelled", f"{self.tag} a queued job cancels")
        jd = self.home / "ui" / "jobs" / jid
        eng = int((jd / ".h3mac" / f"{jid}.engine.pid").read_text())
        runner = api(pg, self.base, f"api/jobs/{jid}")["pid"]
        check(os.getpgid(eng) != os.getpgid(runner), f"{self.tag} engine runs in a process group of its own")
        pg.click(f".running[data-job='{jid}'] [data-act=cancel]")
        r = wait_final(pg, self.base, jid)
        time.sleep(0.2)
        check(r["status"] == "cancelled" and not alive(eng) and not alive(runner) and lock_free(self.home),
              f"{self.tag} cancel: status cancelled, engine and runner gone, run.lock free")
        pg.wait_for_selector(f".history button[data-job='{jid}']")
        # restart the server while a job runs
        jid = self.submit_kind("text", prompt=PROMPTS["text"] + " SLOW")
        self.view("work")
        pg.wait_for_selector(f".running[data-job='{jid}']", timeout=15000)
        runner = api(pg, self.base, f"api/jobs/{jid}")["pid"]
        before = len(api(pg, self.base, "api/jobs")["jobs"])
        self.server.stop()
        check(alive(runner), f"{self.tag} the run goes on while the UI server is down")
        self.server = UIServer(self.home, self.port)
        pg.reload()
        # the event stream retried while the server was down: those connection errors are expected
        self.errors = [e for e in self.errors if "ERR_CONNECTION_REFUSED" not in e and "Could not connect" not in e]
        self.view("work")
        pg.wait_for_selector(f".running[data-job='{jid}']", timeout=15000)
        after = api(pg, self.base, "api/jobs")["jobs"]
        check(len(after) == before and api(pg, self.base, f"api/jobs/{jid}").get("reattached"),
              f"{self.tag} after a restart: {len(after)} jobs kept, the running one re-attached")
        pg.click(f".running[data-job='{jid}'] [data-act=cancel]")
        r = wait_final(pg, self.base, jid)
        check(r["status"] == "cancelled" and not alive(runner) and lock_free(self.home), f"{self.tag} the re-attached run cancels cleanly")

    def close(self):
        check(not [e for e in self.errors if "favicon" not in e], f"{self.tag} no script errors ({self.errors[:3]})")
        self.ctx.close()
        self.browser.close()
        self.server.stop()


def lan_checks(p, shots=None):
    import zxingcpp
    from PIL import Image
    home = Path(tempfile.mkdtemp(prefix="h3ui-lan-"))
    port = free_port()
    srv = UIServer(home, port, lan=True)
    tag = "[lan]"
    try:
        check(srv.lan_url and "?t=" in srv.lan_url, f"{tag} the terminal prints an address with a token")
        lan_base = srv.lan_url.split("?")[0]
        for url, want in ((lan_base + "api/state", 401), (lan_base + "?t=wrong", 401)):
            try:
                urllib.request.urlopen(url, timeout=5)
                code = 200
            except urllib.error.HTTPError as e:
                code = e.code
            check(code == want, f"{tag} {url.replace(srv.lan_url.split('?t=')[1], '<token>').split('//')[1].split('/', 1)[1] or '/'} without the token: {code}")
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 390, "height": 844})
        pg = ctx.new_page()
        resp = pg.goto(srv.lan_url)
        check(resp.status == 200 and pg.url == lan_base, f"{tag} the QR address logs the phone in and leaves the token out of the address bar")
        cookie = [c for c in ctx.cookies() if c["name"] == "h3t"]
        check(cookie and cookie[0]["httpOnly"] and cookie[0]["sameSite"] == "Strict", f"{tag} token kept as an HttpOnly SameSite=Strict cookie")
        check(pg.request.get(lan_base + "api/state").status == 200, f"{tag} with the cookie the API answers")
        r = pg.request.post(lan_base + "api/license/accept", data="{}", headers={"Content-Type": "application/json"})
        check(r.status == 403, f"{tag} a write without a same-origin Origin is refused ({r.status})")
        ctx.close()
        ctx = b.new_context(viewport={"width": 1180, "height": 800}, device_scale_factor=2)
        pg = ctx.new_page()
        pg.goto(srv.base)
        pg.wait_for_selector("#license-dialog[open]")
        pg.check("#license-ok")
        pg.click("#license-accept")
        pg.click("#phone-btn")
        pg.wait_for_selector("#phone-dialog .qr")
        pg.wait_for_function("() => document.querySelector('#phone-dialog .qr').naturalWidth > 0")
        png = pg.locator("#phone-dialog .qr").screenshot()
        codes = zxingcpp.read_barcodes(Image.open(io.BytesIO(png)).convert("L"))
        check([c.text for c in codes] == [srv.lan_url], f"{tag} the QR code on this Mac decodes to the address with the token")
        ctx.close()
        b.close()
    finally:
        srv.stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", help="also write documentation screenshots here")
    ap.add_argument("--shots-only", action="store_true", help="only the screenshots, skip the checks")
    args = ap.parse_args()
    with sync_playwright() as p:
        for browser, w, h, phone in (() if args.shots_only else (("chromium", 1180, 860, False), ("webkit", 390, 844, True))):
            s = Session(p, browser, w, h, phone)
            try:
                s.accept_license()
                s.typing_during_an_upload()
                s.all_kinds()
                s.player_and_actions()
                s.files_changed_while_sending()
                s.sound_of_a_video()
                s.time_on_another_chip()
                s.rerun_without_a_record()
                s.cancel_and_restart()
                s.choose_a_model()
            finally:
                s.close()
        if not args.shots_only:
            lan_checks(p)
        if args.shots:
            import e2e_shots
            e2e_shots.shoot(p, Path(args.shots), UIServer, MEDIA, PROMPTS, FILES, free_port)
    bad = [w for ok, w in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed")
    for w in bad:
        print("FAILED:", w)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
