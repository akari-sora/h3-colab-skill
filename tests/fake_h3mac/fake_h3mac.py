# -*- coding: utf-8 -*-
"""A stand-in for h3mac.py in the web UI and MCP tests: the same commands, files and progress lines, no engine.

    python fake_h3mac.py caps | check | plan <manifest> [--profile P] | run <manifest> [--confirmed] [--profile P]

`run` behaves like h3mac.py where the UI and MCP layers can see it: it takes $H3MAC_HOME/run.lock, starts one
"engine" per job in a session of its own (inheriting the lock, as the real engine does), prints "▶" / "正在做" /
"✅" lines, writes out/<id>.<ext> and out/results.json, and on SIGTERM stops its engine and records the job as
interrupted. Media come from $FAKE_H3_MEDIA (clip.mp4, line.wav, pic.png; see make_media.py).

Words in a prompt change what happens:  SLOW  the engine runs until stopped;  HANG  SLOW, and this process also
ignores SIGTERM (only SIGKILL stops it);  FAILME  the engine fails;  SKIPME  the job is skipped.
$FAKE_H3_STEP: seconds per engine step (default 0.15).  $FAKE_H3_OFF: comma-separated types caps reports off.
$FAKE_H3_SETS: comma-separated model sets caps reports beside the official one; one that starts with "-" is not whole.
"""
import fcntl
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("H3MAC_HOME", "")).expanduser()
STEP_S = float(os.environ.get("FAKE_H3_STEP", "0.15"))
SUFFIX = {"video": ".mp4", "tts": ".wav", "image": ".png"}
SOURCE = {"video": "clip.mp4", "tts": "line.wav", "image": "pic.png"}
ENGINE = r"""
import os, signal, sys, time
steps, step_s, mode = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
if mode == "hang":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
k = 0
while True:
    k += 1
    print(f"  step {min(k, steps)}/{steps} (denoise)  {step_s:.2f}s", flush=True)
    time.sleep(step_s)
    if mode in ("normal", "fail") and k >= steps:
        break
sys.exit(1 if mode == "fail" else 0)
"""


def guard():
    if not str(HOME) or HOME == Path("~/h3").expanduser() or not HOME.is_absolute():
        sys.exit("fake_h3mac: set H3MAC_HOME to a test folder (never the real ~/h3)")


def caps():
    off = set(filter(None, os.environ.get("FAKE_H3_OFF", "").split(",")))
    types = {"video": {"ok": "video" not in off, "modes": {"text": True, "frames": True, "ref": True, "extend": True}}}
    for t in ("image", "tts", "drive_audio"):
        types[t] = {"ok": t not in off}
        if t in off:
            types[t]["reason"] = f"(test) {t} is switched off"
    models = [{"name": "official", "title": "MiniMax", "default": True, "ok": True, "types": types}]
    for name in filter(None, os.environ.get("FAKE_H3_SETS", "").split(",")):
        ok, why = name[0] != "-", f"(test) {name[1:]} is not whole"
        models.append({"name": name.lstrip("-"), "title": f"Test set {name.lstrip('-')}", "default": False, "ok": ok,
                       "types": types if ok else {t: {"ok": False, "reason": why} for t in types}})
    print(json.dumps({"skill": "test", "engine": "test-engine", "engine_pin": "test-engine", "fast_path": True,
                      "types": types, "models": models}, ensure_ascii=False, indent=1))


def plan_one(j, profile):
    t = j["type"]
    if "SKIPME" in j.get("prompt", ""):
        return {"id": j["id"], "type": t, "skip": "(test) this job is skipped"}
    sec = float(j.get("seconds", 5))
    w, h = (480, 864) if j.get("aspect") == "9:16" else (864, 480)
    return {"id": j["id"], "type": t, "task": t, "mode": j.get("mode"), "width": w, "height": h, "seconds": sec,
            "steps": 5 if profile == "preview" else 9, "estimate_s": 12.0, "seed": j.get("seed"), "warnings": []}


def plan(manifest, profile):
    m = json.loads(Path(manifest).read_text(encoding="utf-8"))
    jobs = [plan_one(j, profile) for j in m["jobs"]]
    vids = [p for p in jobs if p["type"] == "video" and "skip" not in p]
    print(json.dumps({"profile": profile, "summary": f"(test) {len(vids)} video(s)", "needs_confirmation":
                      len(vids) >= 2, "jobs": jobs}, ensure_ascii=False, indent=1))


class Stop(Exception):
    pass


def on_signal(signum, _frame):
    raise Stop(f"signal {signum}")


def run(manifest, profile, confirmed):
    guard()
    base = Path(manifest).resolve().parent
    m = json.loads(Path(manifest).read_text(encoding="utf-8"))
    videos = [j for j in m["jobs"] if j["type"] == "video" and "SKIPME" not in j.get("prompt", "")]
    if len(videos) >= 2 and not confirmed:
        sys.exit("兩支以上的影片：先確認規格，再加 --confirmed")
    HOME.mkdir(parents=True, exist_ok=True)
    lock = open(HOME / "run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"❌ 這台 Mac 已經有一批在跑（{HOME / 'run.lock'}）")
    hang = any("HANG" in j.get("prompt", "") for j in m["jobs"])
    signal.signal(signal.SIGTERM, signal.SIG_IGN if hang else on_signal)
    signal.signal(signal.SIGHUP, on_signal)
    out, work = base / "out", base / ".h3mac"
    out.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    res = {}
    t_batch = time.time()

    def save():
        (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"這一批（test）：{len(m['jobs'])} 個工作，profile {profile}", flush=True)
    for j in m["jobs"]:
        jid, t, prompt = j["id"], j["type"], j.get("prompt", "")
        if "SKIPME" in prompt:
            res[jid] = {"type": t, "status": "skipped", "reason": "(test) this job is skipped"}
            print(f"⏭️ {jid}：(test) this job is skipped", flush=True)
            save()
            continue
        mode = "hang" if "HANG" in prompt else "slow" if "SLOW" in prompt else "fail" if "FAILME" in prompt else "normal"
        steps = 4 if profile == "preview" else 8
        seed = j.get("seed") if j.get("seed") is not None else 1000 + len(res)
        print(f"▶ {jid}：(test) {t}、seed {seed}，估計 {steps * STEP_S + 1:.0f} 秒", flush=True)
        res[jid] = {"type": t, "status": "running"}
        save()
        log = open(work / f"{jid}.log", "w")
        engine = subprocess.Popen([sys.executable, "-I", "-c", ENGINE, str(steps), str(STEP_S), mode], stdout=log,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                  pass_fds=(lock.fileno(),))
        (work / f"{jid}.engine.pid").write_text(str(engine.pid))
        t0 = time.time()
        try:
            while engine.poll() is None:
                time.sleep(STEP_S)
                last = ""
                try:
                    last = [x for x in (work / f"{jid}.log").read_text().splitlines() if x.strip()][-1].strip()
                except (OSError, IndexError):
                    pass
                print(f"…{(time.time() - t_batch) / 60:.1f} 分鐘　正在做：{jid}（{last or '載入中'}）", flush=True)
        except Stop as e:
            for sig, wait in ((signal.SIGTERM, 2), (signal.SIGKILL, 2)):
                try:
                    os.killpg(engine.pid, sig)
                    engine.wait(wait)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
            res[jid] = {"type": t, "status": "error", "error": f"中斷（{e}）：引擎已停止，這一段沒有完成"}
            save()
            print(f"⏹ 中止（{e}）：引擎已停止", flush=True)
            sys.exit(130)
        if engine.returncode != 0:
            res[jid] = {"type": t, "status": "error", "error": f"引擎結束碼 {engine.returncode}：(test) failure"}
            print(f"❌ {jid}：{res[jid]['error']}", flush=True)
        else:
            dst = out / f"{jid}{SUFFIX[t]}"
            shutil.copyfile(Path(os.environ["FAKE_H3_MEDIA"]) / SOURCE[t], dst)
            r = {"type": t, "status": "done", "file": dst.name, "seed": seed, "seconds_used": round(time.time() - t0, 2),
                 "profile": profile, "engine": "minimax-h3-mac@test", "model": j.get("model", "official")}
            if t == "video" and j.get("extend"):
                part = out / f"{jid}_part.mp4"
                shutil.copyfile(dst, part)
                r["part_file"] = part.name
            if t == "video" and j.get("drive_audio"):
                r["audio_source"] = "recording"
            res[jid] = r
            print(f"✅ {jid} → out/{dst.name}（{r['seconds_used']} 秒）", flush=True)
        save()
        if res[jid]["status"] != "done" and m.get("stop_on_error"):
            break
    done = sum(1 for v in res.values() if v["status"] == "done")
    print(f"完成：{done}/{len(res)}，檔案在 {out}", flush=True)


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    profile = args[args.index("--profile") + 1] if "--profile" in args else "preview"
    if args[0] == "caps":
        caps()
    elif args[0] == "check":
        print("✅ (test) 引擎、模型、ffmpeg 都在\n✅ 可以開始生成")
    elif args[0] == "plan":
        plan(args[1], profile)
    elif args[0] == "run":
        run(args[1], profile, "--confirmed" in args)
    else:
        sys.exit(f"fake_h3mac: unknown command {args[0]}")


if __name__ == "__main__":
    main()
