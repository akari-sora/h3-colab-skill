# -*- coding: utf-8 -*-
"""Documentation screenshots of `h3mac.py ui`, called by `tests/e2e_ui.py --shots DIR` (fake runner, no GPU).

Everything on screen is synthetic: ffmpeg test patterns for media, no people, a fresh H3MAC_HOME. The LAN dialog shows
a documentation address (192.0.2.10, TEST-NET-1) and an example token instead of this machine's: /api/state and
/api/qr.svg are rewritten in the browser, the server is the real one.

Files, for each language (zh-TW, en):
  <lang>-desktop.png        1180 px: history, the player, an agent's job in the list
  <lang>-phone-form.png     390 px: a reference-video form with uploads and @ tags
  <lang>-phone-consent.png  390 px: the same form further down: the estimate and the voice consent the button waits for
  <lang>-phone-running.png  390 px: the running card (step meter, clock, cancel) and the queue
  <lang>-license.png        390 px: the first-use licence dialog as it opens (the rest of the terms scroll)
  <lang>-lan-qr.png         1180 px: "open on your phone" in LAN mode
"""
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "h3-multimodal-colab" / "scripts"))
import h3jobs  # noqa: E402
import h3ui  # noqa: E402

DOC_URL = "http://192.0.2.10:7865/?t=example-token-docs"
FINAL = h3jobs.FINAL
MCP_JOB = {"id": "teaser", "type": "video", "mode": "text", "aspect": "16:9", "resolution": "480P", "seconds": 5,
           "prompt": "Ink drops bloom in clear water, swirling teal and amber clouds, macro lens, slow motion, soft "
                     "backlight, quiet bubbling sound."}
LANG = {"zh-TW": "zh-TW", "en": "en-US"}


def post(pg, base, path, body):
    r = pg.request.post(base + path, data=json.dumps(body),
                        headers={"Content-Type": "application/json", "Origin": base.rstrip("/")})
    assert r.status in (200, 201), (path, r.status, r.text()[:300])
    return r.json()


def upload(pg, base, media, name):
    r = pg.request.put(base + "api/uploads?name=" + name, data=(media / name).read_bytes(),
                       headers={"Content-Type": "application/octet-stream", "Origin": base.rstrip("/")})
    assert r.status == 201, (name, r.status)
    return r.json()["upload"]


def submit(pg, base, media, kind, prompt, files, consent=False, form=None):
    uploads = {field: [upload(pg, base, media, n) for n in names] for field, names in files}
    body = {"kind": kind, "form": dict({"prompt": prompt}, **(form or {})), "uploads": uploads}
    if consent:
        body["consent"] = True
    return post(pg, base, "api/jobs", body)["id"]


def wait_all(pg, base, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        jobs = pg.request.get(base + "api/jobs").json()["jobs"]
        if all(j["status"] in FINAL for j in jobs):
            return jobs
        time.sleep(0.2)
    raise TimeoutError("jobs did not finish")


def accept(pg):
    pg.wait_for_selector("#license-dialog[open]")
    pg.check("#license-ok")
    pg.click("#license-accept")
    pg.wait_for_selector("#license-dialog:not([open])", state="attached")


def shoot(p, out, UIServer, MEDIA, PROMPTS, FILES, free_port):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for lang, locale in LANG.items():
        home = Path(tempfile.mkdtemp(prefix="h3ui-shots-"))
        port = free_port()
        srv = UIServer(home, port, step="0.05")
        base = srv.base
        try:
            # ---- phone: the licence dialog on the first visit
            wk = p.webkit.launch()
            phone = wk.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, has_touch=True,
                                   is_mobile=True, locale=locale)
            pg = phone.new_page()
            pg.goto(base)
            pg.wait_for_selector("#license-dialog[open]")
            assert pg.evaluate("document.querySelector('#license-dialog').scrollTop") == 0, "not at the title"
            written.append(out / f"{lang}-license.png")
            pg.screenshot(path=written[-1])
            pg.check("#license-ok")
            pg.click("#license-accept")
            pg.wait_for_selector("#license-dialog:not([open])", state="attached")

            # ---- some history: a few finished jobs from the page's API, one from an agent (the MCP server's path)
            submit(pg, base, MEDIA, "image", PROMPTS["image"], FILES["image"], form={"size": "1K"})
            submit(pg, base, MEDIA, "tts", PROMPTS["tts"], [], form={})
            submit(pg, base, MEDIA, "frames", PROMPTS["frames"], FILES["frames"], form={"seconds": 5})
            h3jobs.Store(home, runner=["true"]).submit([MCP_JOB], "video", "preview", source="mcp", confirmed=True)
            fox = submit(pg, base, MEDIA, "text", PROMPTS["text"], [], form={"seconds": 5, "seed": "1234"})
            wait_all(pg, base)

            # ---- phone: a reference-video form, filled, waiting for the voice consent
            pg.goto(base)
            pg.click("#kinds button[data-kind=ref]")
            pg.set_input_files("input[data-field=inputs]", [str(MEDIA / n) for n in ("ref.png", "ref.mp4", "voice.wav")])
            pg.fill("#prompt", PROMPTS["ref"])
            pg.wait_for_function("() => !document.querySelector('.files .bar')", timeout=15000)
            pg.wait_for_selector("#plan .est", timeout=15000)
            pg.wait_for_timeout(300)
            written.append(out / f"{lang}-phone-form.png")
            pg.screenshot(path=written[-1])
            pg.evaluate("() => { const n = document.querySelector('#prompt'); window.scrollTo(0, n.getBoundingClientRect().top"
                        " + window.scrollY - 40); }")
            pg.wait_for_timeout(200)
            written.append(out / f"{lang}-phone-consent.png")
            pg.screenshot(path=written[-1])

            # ---- desktop: history and the player on the fox clip
            ch = p.chromium.launch()
            desk = ch.new_context(viewport={"width": 1180, "height": 860}, device_scale_factor=1, locale=locale)
            dp = desk.new_page()
            dp.goto(base)
            dp.click(f".history button[data-job='{fox}']")
            dp.wait_for_function("() => { const v = document.querySelector('#viewer video'); "
                                 "return v && v.readyState >= 2; }", timeout=15000)
            dp.evaluate("async () => { const v = document.querySelector('#viewer video'); v.muted = true; "
                        "await v.play(); await new Promise((ok) => setTimeout(ok, 1600)); v.pause(); }")
            dp.mouse.move(5, 5)
            dp.wait_for_timeout(800)
            written.append(out / f"{lang}-desktop.png")
            dp.screenshot(path=written[-1])
            desk.close()
            ch.close()

            # ---- phone: a running job (slower fake steps) and one waiting behind it
            srv.stop()
            srv = UIServer(home, port, step="2.5")
            running = submit(pg, base, MEDIA, "text", PROMPTS["extend"], [], form={"seconds": 8})
            queued = submit(pg, base, MEDIA, "image", PROMPTS["image"], [], form={"size": "2K"})
            pg.goto(base)
            pg.click(".tabbar button[data-view=work]")
            pg.wait_for_function(f"() => document.querySelectorAll(\".running[data-job='{running}'] .meter i.on\")"
                                 ".length >= 2", timeout=30000)
            written.append(out / f"{lang}-phone-running.png")
            pg.screenshot(path=written[-1])
            for jid in (queued, running):
                post(pg, base, f"api/jobs/{jid}/cancel", {})
            wait_all(pg, base, 90)
            phone.close()
            wk.close()
        finally:
            srv.stop()

        # ---- desktop, LAN mode: the phone dialog (documentation address in place of this machine's)
        home = Path(tempfile.mkdtemp(prefix="h3ui-shots-lan-"))
        srv = UIServer(home, free_port(), lan=True)
        try:
            ch = p.chromium.launch()
            desk = ch.new_context(viewport={"width": 1180, "height": 860}, device_scale_factor=1, locale=locale)
            dp = desk.new_page()

            def state(route):
                r = route.fetch()
                body = r.json()
                body["lan_url"] = DOC_URL
                route.fulfill(response=r, body=json.dumps(body), content_type="application/json")

            dp.route("**/api/state", state)
            dp.route("**/api/qr.svg", lambda route: route.fulfill(status=200, content_type="image/svg+xml",
                                                                    body=h3ui.qr_svg(DOC_URL)))
            dp.goto(srv.base)
            accept(dp)
            dp.click("#phone-btn")
            dp.wait_for_function("() => { const q = document.querySelector('#phone-dialog .qr'); "
                                 "return q && q.naturalWidth > 0; }")
            text = dp.inner_text("#phone-dialog")
            assert srv.lan_url.split("?t=")[1] not in text and DOC_URL in text, "real token or address on screen"
            written.append(out / f"{lang}-lan-qr.png")
            dp.screenshot(path=written[-1])
            desk.close()
            ch.close()
        finally:
            srv.stop()
    for f in written:
        print(f"shot {f} ({f.stat().st_size // 1024} KB)", flush=True)
    return written
