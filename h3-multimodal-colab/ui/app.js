/* MiniMax H3 local UI: forms, queue, history, player. No framework, no network beyond this server. */
"use strict";

const STR = {
  "zh-TW": {
    subtitle: "在這台 Mac 上生成", phone: "手機", new_job: "新工作", jobs: "工作", generate: "開始生成",
    history: "做過的", history_empty: "還沒有做過東西。選一種工作、寫好提示詞，按「開始生成」。",
    powered: "Powered by MiniMax H3。公開發布產出時請標明是 AI 生成。", license_link: "授權條款",
    license_title: "開始之前：MiniMax H3 授權",
    license_intro: "這個介面用 MiniMax H3 在你的 Mac 上生成。使用 H3 和它的產出，要遵守 MiniMax H3 Community License Agreement 和它的使用政策，重點如下：",
    license_full: "閱讀授權全文", license_check: "我已閱讀並同意 MiniMax H3 授權條款和使用政策。", license_accept: "同意並開始",
    consent: "這些聲音和錄音是我自己的，或已經取得本人同意（MiniMax H3 使用政策第 13 條：不得未經同意冒充他人）。",
    mac_busy: "這台 Mac 正在跑另一批（不是從這個介面送的），做完才會開始這裡排隊的工作。",
    phone_title: "用手機開", close: "關閉",
    phone_lan: "用自己的手機掃這個 QR code（和這台 Mac 同一個網路）。網址含通行碼，只給你自己的裝置用；讓別人用之前，先看 MiniMax H3 授權第 III.1、V.2、V.5 條（給對方授權全文、讓對方受條款約束、做好防護和舉報管道）。",
    phone_local: "現在只有這台 Mac 連得到。要用手機開，關掉這個介面後改用：",
    phone_remote: "QR code 只在這台 Mac 上顯示。",
    k_text: "文生影片", k_frames: "首尾格", k_ref: "參考生成", k_extend: "延伸", k_drive: "對嘴", k_tts: "配音", k_image: "圖片", k_video: "影片", k_batch: "一批", sep: "：",
    kd_text: "只用文字生成一段有聲音的影片。", kd_frames: "給首格、尾格（或其中一張），讓影片從那裡開始、在那裡結束。",
    kd_ref: "用照片、影片、聲音當參考（人物、場景、動作、音色）。", kd_extend: "接著一段影片往下演，做好自動接回原片。",
    kd_drive: "拿一段錄音（唱歌、台詞）驅動畫面，嘴型跟著錄音，成品的聲音就是原錄音。",
    kd_tts: "說一句台詞：照描述設計聲音，或用一段聲音當音色參考。", kd_image: "文生圖；或放圖片進來改（第 1 張是要改的那張）。",
    f_prompt: "提示詞", f_seconds: "秒數", f_aspect: "比例", f_resolution: "解析度", f_profile: "品質", f_seed: "seed",
    f_model: "模型", m_official: "官方（MiniMax）", model_used: "模型 {m}", f_size: "大小", f_lead_in: "自動處理開頭（加一聲「嗯」再切掉，開頭比較乾淨）",
    f_first: "首格圖片", f_last: "尾格圖片", f_inputs_ref: "參考素材（圖片、影片、聲音）", f_inputs_extend: "加參考（選填：圖片、聲音）",
    f_extend: "要延伸的影片", f_drive_audio: "錄音（15 秒以內）", f_inputs_drive: "人物或場景圖（選填）",
    f_voices: "參考聲音（選填，最多 3 段）", f_inputs_image: "要改的圖和參考圖（選填，最多 8 張）",
    preview: "試拍", quality: "定稿", auto: "照圖片", seed_ph: "留空＝隨機", seconds_auto: "留空＝依字數",
    m_image: "圖片", m_video: "影片", m_audio: "音訊", pick: "選檔案", or_drop: "或拖進來", remove: "移除", uploading: "上傳中", from_job: "取自先前的工作",
    hint_video: "用英文完整描述（主體、動作、場景、光線、運鏡、聲音；350 字以上最好），太短 H3 可能會在畫面上燒字幕。台詞寫成 <d>[Mandarin] 台詞。</d>。",
    hint_refs: "點素材的標籤插進提示詞，例如 @圖片1；沒點名的素材不會用到。",
    hint_tts: "寫出誰在說、怎麼說，台詞照原文。沒有參考聲音時，描述一定要寫性別和年紀。",
    hint_image: "描述畫面；改圖時用 @圖片1 指要改的那張。",
    est: "預估約 {t}", est_other_chip: "照 24 GB 的 M6 算的：這顆晶片沒有量過", est_detail: "{w}×{h}，{s} 秒", skip_here: "這台 Mac 會跳過：", checking: "估算中…",
    need_prompt: "先寫提示詞", need_files: "還缺檔案：{f}", need_consent: "勾選上面的聲音同意，才能送出",
    kind_off: "這台 Mac 還不能做：", queued: "排隊中", running: "生成中", waiting: "等待中",
    cancel: "取消", cancelling: "取消中…", st_done: "完成", st_partial: "部分完成", st_error: "失敗", st_skipped: "跳過",
    st_cancelled: "已取消", st_interrupted: "中斷", st_queued: "排隊中", st_running: "生成中",
    rerun_same: "同設定重跑", rerun_new: "換 seed 重跑", edit: "改設定再做", extend_this: "接著往下演", download: "下載",
    delete: "刪除", delete_confirm: "從紀錄刪掉這個工作和它的檔案？", step: "第 {k}/{n} 步", loading: "載入中", doing: "正在做：{j}",
    elapsed_of: "／預估 {t}", seed_used: "seed {s}", took: "花了 {t}", details: "設定與紀錄", from_mcp: "agent 送的",
    idle: "閒置", busy_n: "{n} 個在跑或排隊", count: "{n} 個", sec: "{n} 秒", min: "{n} 分鐘",
    error_generic: "沒有成功：{m}", lang_btn: "EN", license_needed: "要先同意授權才能生成",
  },
  en: {
    subtitle: "On this Mac", sep: ": ", phone: "Phone", new_job: "New job", jobs: "Jobs", generate: "Generate",
    history: "History", history_empty: "Nothing made yet. Pick a job type, write a prompt and press Generate.",
    powered: "Powered by MiniMax H3. Say that outputs are AI-generated when you publish them.", license_link: "License",
    license_title: "Before you start: the MiniMax H3 licence",
    license_intro: "This interface runs MiniMax H3 on your Mac. Using H3 and its outputs is governed by the MiniMax H3 Community License Agreement and its Acceptable Use Policy. The key points:",
    license_full: "Read the full licence", license_check: "I have read and accept the MiniMax H3 licence and its Acceptable Use Policy.",
    license_accept: "Accept and start",
    consent: "These voices and recordings are my own, or I have the person's consent (MiniMax H3 AUP 13: no impersonation without consent).",
    mac_busy: "This Mac is running another batch (not from this interface); queued jobs start when it is done.",
    phone_title: "Open on your phone", close: "Close",
    phone_lan: "Scan this with your own phone (same network as this Mac). The address carries a pass token: for your own devices only. Before anyone else uses it, see sections III.1, V.2 and V.5 of the MiniMax H3 licence: a copy of it for them, terms that bind them, safeguards and a way to report violations.",
    phone_local: "Only this Mac can reach this page now. To use your phone, quit and start it with:",
    phone_remote: "The QR code is shown on this Mac only.",
    k_text: "Text to video", k_frames: "First/last frame", k_ref: "References", k_extend: "Extend", k_drive: "Lip-sync", k_tts: "Voice line", k_image: "Picture", k_video: "Video", k_batch: "Batch",
    kd_text: "A clip with sound from words alone.", kd_frames: "Give a first frame, a last frame or both; the clip starts and ends there.",
    kd_ref: "Pictures, videos and sounds as references (people, places, motion, voice).", kd_extend: "Continue a clip; the result is joined back onto it.",
    kd_drive: "A recording (singing, lines) drives the picture; the lips follow it and the clip's sound is the recording itself.",
    kd_tts: "A spoken line: design a voice from a description, or use a recording as the timbre.", kd_image: "Text to picture, or edit pictures (the first one is the one edited).",
    f_prompt: "Prompt", f_seconds: "Seconds", f_aspect: "Aspect", f_resolution: "Resolution", f_profile: "Quality", f_seed: "Seed",
    f_model: "Model", m_official: "Official (MiniMax)", model_used: "model {m}", f_size: "Size", f_lead_in: "Clean start (adds a short \"mm\" and cuts it off)",
    f_first: "First frame", f_last: "Last frame", f_inputs_ref: "References (pictures, videos, sounds)", f_inputs_extend: "More references (optional: pictures, sounds)",
    f_extend: "Clip to extend", f_drive_audio: "Recording (up to 15 s)", f_inputs_drive: "Person or scene picture (optional)",
    f_voices: "Voice references (optional, up to 3)", f_inputs_image: "Picture to edit and references (optional, up to 8)",
    preview: "Preview", quality: "Final", auto: "From picture", seed_ph: "random", seconds_auto: "from the text",
    m_image: "Picture", m_video: "Video", m_audio: "Audio", pick: "Choose files", or_drop: "or drop them here", remove: "Remove", uploading: "Uploading", from_job: "From an earlier job",
    hint_video: "Describe it fully in English (subject, action, place, light, camera, sound; 350+ words works best); a short prompt can make H3 burn captions into the picture. Lines go in <d>[English] line.</d>.",
    hint_refs: "Tap a file's tag to put it in the prompt, e.g. @圖片1; files the prompt does not name are not used.",
    hint_tts: "Say who speaks and how; write the line as it is spoken. Without a voice reference, give gender and age.",
    hint_image: "Describe the picture; when editing, name the edited one @圖片1.",
    est: "About {t}", est_other_chip: "Worked out for a 24 GB M6: not measured on this chip", est_detail: "{w}×{h}, {s} s", skip_here: "This Mac will skip it: ", checking: "Estimating…",
    need_prompt: "Write a prompt first", need_files: "Still missing: {f}", need_consent: "Tick the voice consent above to send it",
    kind_off: "This Mac cannot make this yet: ", queued: "Queued", running: "Generating", waiting: "Waiting",
    cancel: "Cancel", cancelling: "Cancelling…", st_done: "Done", st_partial: "Partly done", st_error: "Failed", st_skipped: "Skipped",
    st_cancelled: "Cancelled", st_interrupted: "Interrupted", st_queued: "Queued", st_running: "Generating",
    rerun_same: "Run again, same seed", rerun_new: "Run again, new seed", edit: "Change and redo", extend_this: "Continue this clip", download: "Download",
    delete: "Delete", delete_confirm: "Delete this job and its files from the history?", step: "step {k}/{n}", loading: "loading", doing: "working on {j}",
    elapsed_of: " / about {t}", seed_used: "seed {s}", took: "took {t}", details: "Settings and log", from_mcp: "from an agent",
    idle: "Idle", busy_n: "{n} running or queued", count: "{n}", sec: "{n} s", min: "{n} min",
    err_upload_gone: "The uploaded file is gone (uploads are kept for a day); choose it again",
    err_bad_upload: "That upload is not valid; choose the file again", err_too_large: "The file is too large (2 GB at most)",
    err_bad_type: "Only pictures, sound and video files", err_short_upload: "The upload was cut off; try again",
    err_bad_history: "That earlier job or its file is gone", err_license_required: "Accept the MiniMax H3 licence first",
    err_license_record: "Your acceptance could not be saved. Set MINIMAX_H3_LICENSE_RECORD to a file you can write and start the UI again",
    err_consent_required: "Confirm the voice consent first (AUP 13)", err_no_job: "That job is gone",
    err_busy: "The job is still running; cancel it first", err_token_required: "This device needs the access token: scan the QR code on the Mac",
    error_generic: "That did not work: {m}", lang_btn: "中文", license_needed: "Accept the licence first",
  },
};

const KINDS = [
  { id: "text", cap: ["video", "text"], files: [], opts: ["seconds", "aspect", "resolution", "profile", "seed"], hint: "hint_video" },
  { id: "frames", cap: ["video", "frames"], files: [{ f: "first", media: ["image"], max: 1 }, { f: "last", media: ["image"], max: 1 }],
    opts: ["seconds", "aspect", "resolution", "profile", "seed"], hint: "hint_video", aspectDefault: "auto" },
  { id: "ref", cap: ["video", "ref"], files: [{ f: "inputs", label: "f_inputs_ref", media: ["image", "video", "audio"], max: 9, refs: true }],
    opts: ["seconds", "aspect", "resolution", "profile", "seed"], hint: "hint_video" },
  { id: "extend", cap: ["video", "extend"], files: [{ f: "extend", media: ["video"], max: 1 }, { f: "inputs", label: "f_inputs_extend", media: ["image", "audio"], max: 8, refs: true }],
    opts: ["seconds", "aspect", "resolution", "profile", "seed"], hint: "hint_video" },
  { id: "drive", cap: ["drive_audio"], files: [{ f: "drive_audio", media: ["audio"], max: 1 }, { f: "inputs", label: "f_inputs_drive", media: ["image"], max: 8, refs: true }],
    opts: ["aspect", "resolution", "profile", "seed"], hint: "hint_video" },
  { id: "tts", cap: ["tts"], files: [{ f: "voices", media: ["audio"], max: 3, refs: true }], opts: ["seconds_opt", "lead_in", "seed"], hint: "hint_tts" },
  { id: "image", cap: ["image"], files: [{ f: "inputs", label: "f_inputs_image", media: ["image"], max: 8, refs: true }], opts: ["size", "aspect", "seed"], hint: "hint_image", aspectDefault: "auto" },
];
const EXT = {
  image: [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic"],
  audio: [".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus"],
  video: [".mp4", ".mov", ".m4v", ".webm", ".mkv"],
};
const ACCEPT = { image: "image/*,.heic", audio: "audio/*", video: "video/*" };
const TAG = { image: "圖片", video: "影片", audio: "音訊" };
const FINAL = new Set(["done", "partial", "error", "skipped", "cancelled", "interrupted"]);

const S = {
  lang: pickLang(), kind: "text", forms: {}, files: {}, jobs: [], caps: null, license: null, selected: null,
  detail: null, view: "compose", lanUrl: null, lan: false, macBusy: false, planSeq: 0, consent: false, voice: false, model: null,
};

function pickLang() {
  try { const v = localStorage.getItem("h3-lang"); if (v && STR[v]) return v; } catch (e) { /* private mode */ }
  return (navigator.language || "").toLowerCase().startsWith("zh") ? "zh-TW" : "en";
}
function t(key, vars) {
  let s = (STR[S.lang] && STR[S.lang][key]) || STR["zh-TW"][key] || key;
  for (const [k, v] of Object.entries(vars || {})) s = s.replace("{" + k + "}", v);
  return s;
}
const $ = (sel, root) => (root || document).querySelector(sel);
function kindName(k) { const s = t("k_" + k); return s === "k_" + k ? k : s; } // agents send "video", "batch", …
function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k === "style") n.style.cssText = v; // CSSOM: allowed under the page's style-src 'self'
    else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) n.append(kid.nodeType ? kid : document.createTextNode(kid));
  return n;
}
function dur(sec) {
  if (sec === null || sec === undefined || isNaN(sec)) return "";
  return sec < 90 ? t("sec", { n: Math.max(1, Math.round(sec)) }) : t("min", { n: Math.round(sec / 60) });
}
function clock(sec) {
  sec = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return (h ? h + ":" + String(m).padStart(2, "0") : String(m).padStart(2, "0")) + ":" + String(s).padStart(2, "0");
}
function mediaOf(name) {
  const ext = (name.match(/\.[^.]+$/) || [""])[0].toLowerCase();
  return Object.keys(EXT).find((k) => EXT[k].includes(ext)) || null;
}

// the server's messages are in Chinese; the English page has its own for the ones a person can run into
function serverText(data, fallback) {
  const k = data && data.error ? "err_" + data.error : null;
  return (k && STR[S.lang][k]) || (data && data.message) || fallback;
}
async function api(method, path, body) {
  const opts = { method, headers: {}, credentials: "same-origin" };
  if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch (e) { data = null; }
  if (!r.ok) {
    const err = new Error(serverText(data, r.statusText));
    err.code = data && data.error; err.status = r.status;
    throw err;
  }
  return data;
}

/* ---------------------------------------------------------------- licence */
function showLicense() {
  const d = $("#license-dialog");
  const pts = (S.license.points && (S.license.points[S.lang] || S.license.points.en)) || [];
  const ul = $("#license-points");
  ul.replaceChildren(...pts.map((p) => { // "label (section): text", the label in bold
    const m = /^(.+?(?:：|: ))(.*)$/s.exec(p);
    return m ? el("li", {}, el("strong", { text: m[1] }), m[2]) : el("li", { text: p });
  }));
  $("#license-full").href = S.license.url;
  $("#license-ok").checked = false;
  $("#license-accept").disabled = true;
  if (!d.open) d.showModal();
  $("#license-title").focus({ preventScroll: true });  // not the link near the end: that scrolled the first terms away
  d.scrollTop = 0;
}
// An existing install has a record but nobody was asked: the page shows the terms, and jobs still run (the server agrees)
function mayGenerate() { return !!S.license && (S.license.accepted || !!S.license.record); }
function wireLicense() {
  const d = $("#license-dialog");
  d.addEventListener("cancel", (e) => { if (!mayGenerate()) e.preventDefault(); });
  d.addEventListener("close", () => { if (!mayGenerate()) showLicense(); });  // a second Esc closes it without "cancel"
  $("#license-ok").addEventListener("change", (e) => { $("#license-accept").disabled = !e.target.checked; });
  $("#license-accept").addEventListener("click", async () => {
    $("#license-accept").disabled = true;
    try {
      await api("POST", "/api/license/accept", {});
      S.license.accepted = true;
      d.close();
      updateSubmit();
    } catch (e) {
      alert(t("error_generic", { m: e.message }));
      $("#license-accept").disabled = !$("#license-ok").checked;
      if (mayGenerate()) d.close(); // not saved, but this install may go on: the next visit asks again
    }
  });
}

/* ---------------------------------------------------------------- kinds and form */
// The model sets of this install; with only one there is nothing to choose and the page looks as it always did
function models() { return (S.caps && S.caps.models) || []; }
function modelNow() { return models().find((m) => m.name === S.model) || models().find((m) => m.default) || null; }
function capOk(kind) {
  const m = modelNow(), c = (m && m.types) || (S.caps && S.caps.types);
  if (!c) return { ok: true };
  const [type, mode] = kind.cap;
  const tc = c[type];
  if (!tc) return { ok: false, reason: "" };
  if (!tc.ok) return { ok: false, reason: tc.reason || "" };
  if (mode && tc.modes && tc.modes[mode] === false) return { ok: false, reason: (c.video && c.video.reason) || "" };
  return { ok: true };
}
function kindSpec(id) { return KINDS.find((k) => k.id === (id || S.kind)); }
function form() {
  const k = kindSpec();
  if (!S.forms[k.id]) S.forms[k.id] = { prompt: "", seconds: 5, aspect: k.aspectDefault || "16:9", resolution: "480P", profile: "preview", seed: "", size: "2K", lead_in: true };
  return S.forms[k.id];
}
function files(field) {
  const key = S.kind + ":" + field;
  if (!S.files[key]) S.files[key] = [];
  return S.files[key];
}

function renderKinds() {
  const nav = $("#kinds");
  nav.replaceChildren(...KINDS.map((k) => {
    const c = capOk(k);
    return el("button", {
      type: "button", role: "tab", "aria-selected": String(k.id === S.kind), class: c.ok ? "" : "off",
      "data-kind": k.id, onclick: () => { if (S.kind !== k.id) $("#consent").checked = false; S.kind = k.id; renderForm(); },
    }, t("k_" + k.id));
  }));
}

function renderForm() {
  renderKinds();
  const k = kindSpec(), f = form(), c = capOk(k);
  const note = $("#kind-note");
  note.hidden = false;
  note.className = "kind-note" + (c.ok ? "" : " warn");
  note.textContent = c.ok ? t("kd_" + k.id) : t("kind_off") + (c.reason || "");
  const box = $("#fields");
  const parts = [];
  for (const spec of k.files) parts.push(fileField(spec));
  const ta = el("textarea", { id: "prompt", name: "prompt", rows: 7, spellcheck: "false",
    oninput: (e) => { f.prompt = e.target.value; changed(); } });
  ta.value = f.prompt;
  parts.push(el("div", { class: "field" }, el("label", { for: "prompt", text: t("f_prompt") }), ta,
    el("div", { id: "ref-chips" }, refChips(k)), el("p", { class: "hint", text: t(k.hint) + (k.files.some((x) => x.refs) ? " " + t("hint_refs") : "") })));
  const row = el("div", { class: "row" }), extras = [];
  for (const o of models().length > 1 ? [...k.opts, "model"] : k.opts) {
    const n = optField(o, f, k);
    if (!n) continue;
    if (o === "profile" || o === "lead_in") extras.push(n); else row.append(n);
  }
  box.replaceChildren(...parts, row, ...extras);
  updateConsent();
  changed();
}

// After an upload or a sent job: only the file rows and the reference chips. Rebuilding the form would take the prompt
// box away from someone typing in it.
function refreshFiles() {
  const k = kindSpec();
  for (const spec of k.files) $(`[data-files="${spec.f}"]`).replaceWith(fileField(spec));
  $("#ref-chips").replaceChildren(...[refChips(k)].filter(Boolean));
  changed();
}

function optField(o, f, k) {
  const wrap = (id, label, input) => el("div", { class: "field" }, el("label", { for: id, text: label }), input);
  const sel = (id, values, labels) => {
    const s = el("select", { id, onchange: (e) => { f[id] = e.target.value; changed(); } },
      values.map((v, i) => el("option", { value: v, text: labels ? labels[i] : v })));
    s.value = f[id];
    return s;
  };
  if (o === "seconds") {
    const s = sel("seconds", ["2", "3", "4", "5", "6", "8", "10", "12", "15"]);
    s.value = String(f.seconds);
    return wrap("seconds", t("f_seconds"), s);
  }
  if (o === "seconds_opt") {
    const i = el("input", { type: "number", id: "seconds", min: 2, max: 15, step: 0.5, placeholder: t("seconds_auto"),
      inputmode: "decimal", oninput: (e) => { f.seconds_opt = e.target.value; changed(); } });
    i.value = f.seconds_opt || "";
    return wrap("seconds", t("f_seconds"), i);
  }
  if (o === "aspect") {
    const vals = (k.aspectDefault === "auto" ? ["auto"] : []).concat(["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]);
    return wrap("aspect", t("f_aspect"), sel("aspect", vals, vals.map((v) => (v === "auto" ? t("auto") : v))));
  }
  if (o === "resolution") return wrap("resolution", t("f_resolution"), sel("resolution", ["480P", "720P"]));
  if (o === "model") {
    const s = el("select", { id: "model", onchange: (e) => { S.model = e.target.value; renderForm(); } },
      models().map((m) => el("option", { value: m.name, text: m.name === "official" ? t("m_official") : `${m.name}: ${m.title}` })));
    s.value = modelNow().name;
    return wrap("model", t("f_model"), s);
  }
  if (o === "size") return wrap("size", t("f_size"), sel("size", ["1K", "1.3K", "1.6K", "2K", "2.7K"]));
  if (o === "seed") {
    const i = el("input", { type: "text", id: "seed", inputmode: "numeric", placeholder: t("seed_ph"), autocomplete: "off",
      oninput: (e) => { f.seed = e.target.value.replace(/[^0-9]/g, ""); e.target.value = f.seed; changed(); } });
    i.value = f.seed || "";
    return wrap("seed", t("f_seed"), i);
  }
  if (o === "profile") {
    const seg = el("div", { class: "seg", role: "group", "aria-label": t("f_profile") },
      ["preview", "quality"].map((p) => el("button", { type: "button", "aria-pressed": String(f.profile === p),
        onclick: () => { f.profile = p; renderForm(); } }, t(p))));
    return el("div", { class: "field" }, el("span", { class: "label", text: t("f_profile") }), seg);
  }
  if (o === "lead_in") {
    const c = el("input", { type: "checkbox", id: "lead_in", onchange: (e) => { f.lead_in = e.target.checked; changed(); } });
    c.checked = f.lead_in !== false;
    return el("div", { class: "field" }, el("label", { class: "check" }, c, el("span", { text: t("f_lead_in") })));
  }
  return null;
}

function refChips(k) {
  const out = [];
  for (const spec of k.files.filter((x) => x.refs)) {
    const count = { image: 0, video: 0, audio: 0 };
    if (k.id === "drive") count.audio = 1; // @音訊1 is the recording
    for (const item of files(spec.f)) {
      if (!item.media) continue;
      count[item.media] += 1;
      const tag = k.id === "tts" ? `<Audio ${count.audio}>` : `@${TAG[item.media]}${count[item.media]}`;
      out.push(el("button", { type: "button", class: "chip", title: item.name, onclick: () => insertAtCursor(tag) }, tag));
    }
  }
  if (k.id === "drive" && files("drive_audio").length) {
    out.unshift(el("button", { type: "button", class: "chip", onclick: () => insertAtCursor("@音訊1") }, "@音訊1"));
  }
  return out.length ? el("div", { class: "chips" }, out) : null;
}
function insertAtCursor(text) {
  const ta = $("#prompt");
  const a = ta.selectionStart ?? ta.value.length, b = ta.selectionEnd ?? ta.value.length;
  ta.value = ta.value.slice(0, a) + text + ta.value.slice(b);
  ta.selectionStart = ta.selectionEnd = a + text.length;
  ta.focus();
  form().prompt = ta.value;
  changed();
}

function fileField(spec) {
  const list = files(spec.f);
  const id = "file-" + spec.f;
  const input = el("input", { type: "file", id, multiple: spec.max > 1 ? true : null,
    accept: spec.media.map((m) => ACCEPT[m]).join(","), "data-field": spec.f,
    onchange: (e) => { addFiles(spec, [...e.target.files]); e.target.value = ""; } });
  const ul = el("ul", { class: "files" }, list.map((item, i) => fileRow(spec, item, i)));
  const drop = el("div", { class: "drop" },
    list.length < spec.max ? el("label", { class: "pick", for: id, text: t("pick") }) : null,
    list.length < spec.max ? el("span", { class: "hint", text: " " + t("or_drop") }) : null, input, ul);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); addFiles(spec, [...e.dataTransfer.files]); });
  return el("div", { class: "field", "data-files": spec.f },
    el("span", { class: "label", text: t(spec.label || "f_" + spec.f) + (spec.max > 1 ? ` (${list.length}/${spec.max})` : "") }), drop);
}
function fileRow(spec, item, i) {
  let thumb;
  if (item.media === "image" && item.url) thumb = el("img", { class: "thumb", src: item.url, alt: "" });
  else thumb = el("span", { class: "thumb", text: item.media === "audio" ? "♪" : item.media === "video" ? "▶" : "?" });
  const meta = el("div", {}, el("div", { class: "name", text: item.name }),
    el("div", { class: "tag", text: item.ref ? t("from_job") : item.error ? item.error : item.uid ? (item.media ? t("m_" + item.media) : "") : t("uploading") }),
    !item.uid && !item.ref && !item.error ? el("div", { class: "bar" }, el("i", { "data-up": item.key, style: `width:${Math.round((item.progress || 0) * 100)}%` })) : null);
  return el("li", {}, thumb, meta, el("button", { type: "button", class: "quiet", "aria-label": t("remove") + " " + item.name,
    onclick: () => { files(spec.f).splice(i, 1); if (item.url) URL.revokeObjectURL(item.url); renderForm(); } }, "✕"));
}
function addFiles(spec, picked) {
  const list = files(spec.f);
  for (const file of picked) {
    if (list.length >= spec.max) break;
    const media = mediaOf(file.name);
    if (!media || !spec.media.includes(media)) {
      showError(`${file.name}: ${t("need_files", { f: spec.media.map((m) => t("m_" + m)).join("/") })}`);
      continue;
    }
    const item = { name: file.name, media, progress: 0, key: Math.random().toString(36).slice(2),
      url: media === "image" ? URL.createObjectURL(file) : null };
    list.push(item);
    upload(file, item);
  }
  renderForm();
}
function upload(file, item) {
  const x = new XMLHttpRequest();
  x.open("PUT", "/api/uploads?name=" + encodeURIComponent(file.name));
  x.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    item.progress = e.loaded / e.total;
    const bar = document.querySelector(`[data-up="${item.key}"]`);
    if (bar) bar.style.width = Math.round(item.progress * 100) + "%";
  };
  x.onload = () => {
    try {
      const r = JSON.parse(x.responseText);
      if (x.status === 201) { item.uid = r.upload; item.name = r.name; } else item.error = serverText(r, x.statusText);
    } catch (e) { item.error = x.statusText; }
    refreshFiles();
  };
  x.onerror = () => { item.error = "upload failed"; refreshFiles(); };
  x.send(file);
}

/* ---------------------------------------------------------------- consent, plan, submit */
function needsConsent() {
  const k = kindSpec();
  if (k.id === "drive") return true;
  if (k.id === "tts") return files("voices").length > 0;
  if (k.id === "ref" || k.id === "extend") return S.voice || files("inputs").some((x) => x.media === "audio");
  return false;
}
function updateConsent() {
  const need = needsConsent();
  $("#consent-box").hidden = !need;
  if (!need) { $("#consent").checked = false; }
}
function body() {
  const k = kindSpec(), f = form(), uploads = {};
  for (const spec of k.files) uploads[spec.f] = files(spec.f).map((x) => x.ref || x.uid).filter(Boolean);
  const out = { prompt: f.prompt, aspect: f.aspect, resolution: f.resolution, seed: f.seed, size: f.size };
  if (k.opts.includes("seconds")) out.seconds = Number(f.seconds);
  if (k.opts.includes("seconds_opt") && f.seconds_opt) out.seconds = Number(f.seconds_opt);
  if (k.opts.includes("lead_in")) out.lead_in = f.lead_in !== false;
  if (models().length > 1) out.model = modelNow().name;
  const profile = k.opts.includes("profile") ? f.profile : "preview";
  return { kind: k.id, profile, form: out, uploads, consent: $("#consent").checked };
}
function missing() {
  const k = kindSpec(), f = form(), out = [];
  if (!f.prompt.trim()) return t("need_prompt");
  const pending = k.files.some((s) => files(s.f).some((x) => !x.uid && !x.ref && !x.error));
  if (pending) return t("uploading");
  const need = { frames: () => !files("first").length && !files("last").length, ref: () => !files("inputs").some((x) => x.media !== "audio"),
    extend: () => !files("extend").length, drive: () => !files("drive_audio").length };
  if (need[k.id] && need[k.id]()) {
    const which = { frames: "f_first", ref: "f_inputs_ref", extend: "f_extend", drive: "f_drive_audio" }[k.id];
    out.push(t(which));
  }
  if (out.length) return t("need_files", { f: out.join("、") });
  if (needsConsent() && !$("#consent").checked) return t("need_consent");
  return null;
}
let planTimer = null;
function setVoice(v) { // the server looked: a video of the form has sound, which goes along as a voice reference
  if (S.voice === v) return;
  S.voice = v;
  updateConsent();
  updateSubmit();
}
function changed() {
  updateConsent();
  updateSubmit();
  clearTimeout(planTimer);
  const why = missing();
  const box = $("#plan");
  // the estimate does not wait for the consent tick (the button does): the box above the button already asks for it
  if (why && why !== t("need_consent")) { setVoice(false); box.replaceChildren(el("span", { text: why })); return; }
  planTimer = setTimeout(runPlan, 500);
}
async function runPlan() {
  const seq = ++S.planSeq, box = $("#plan");
  box.replaceChildren(el("span", { text: t("checking") }));
  try {
    const p = await api("POST", "/api/plan", body());
    if (seq !== S.planSeq) return;
    setVoice(!!p.voice);
    const j = p.jobs[0] || {};
    if (j.skip) { box.replaceChildren(el("p", { class: "skip", text: t("skip_here") + j.skip })); return; }
    const kids = [el("span", { class: "est", text: t("est", { t: dur(j.estimate_s || p.estimate_s) }) })];
    if (j.width) kids.push(el("span", { text: "  " + t("est_detail", { w: j.width, h: j.height, s: j.seconds }) }));
    if (p.estimate_measured === false) kids.push(el("p", { text: t("est_other_chip") }));
    for (const w of j.warnings || []) kids.push(el("p", { class: "warn", text: w }));
    box.replaceChildren(...kids);
  } catch (e) {
    if (seq === S.planSeq) box.replaceChildren(el("p", { class: "skip", text: e.message }));
  }
}
function updateSubmit() {
  const k = kindSpec();
  const off = !capOk(k).ok || !!missing();
  $("#submit").disabled = off;
}
function showError(msg) {
  const p = $("#form-error");
  p.textContent = msg;
  p.hidden = !msg;
  if (msg) setTimeout(() => { if (p.textContent === msg) p.hidden = true; }, 8000);
}
function jobRefused(err) { // the licence record can go away while the page is open
  if (err.code === "license_required") { S.license.accepted = false; S.license.record = null; showLicense(); }
  if (err.code === "consent_required") setVoice(true); // sent before the estimate came back
  showError(t("error_generic", { m: err.message }));
}
async function submit(e) {
  e.preventDefault();
  if (!mayGenerate()) { showLicense(); return; }
  if (missing()) return;
  $("#submit").disabled = true;
  try {
    const k = kindSpec(), sent = k.files.map((spec) => files(spec.f).filter((x) => x.ref || x.uid));
    const rec = await api("POST", "/api/jobs", body());
    $("#consent").checked = false; // consent is given per job
    showError("");
    if (k.files.length) { // so the same form can be sent again (a new seed, a changed prompt)
      try {
        const d = await api("GET", `/api/jobs/${rec.id}`);
        // only the sent files themselves: one added since the click stays, one removed does not come back
        k.files.forEach((spec, n) => {
          const copies = jobFiles(d, spec);
          if (copies.length === sent[n].length) sent[n].forEach((item, i) => Object.assign(item, copies[i]));
        });
        refreshFiles();
      } catch (err2) { /* form stays as it is */ }
    }
    S.selected = rec.id;
    setView("work");
    await refreshJobs();
  } catch (err) { jobRefused(err); } finally { updateSubmit(); }
}

/* ---------------------------------------------------------------- jobs */
async function refreshJobs() {
  const r = await api("GET", "/api/jobs");
  setJobs(r.jobs);
}
function setJobs(jobs, macBusy) {
  S.jobs = jobs;
  if (macBusy !== undefined) S.macBusy = macBusy;
  renderJobs();
}
function statusText(j) {
  if (j.status === "queued" && j.waiting) return t("waiting");
  return t("st_" + j.status);
}
function renderJobs() {
  const active = S.jobs.filter((j) => !FINAL.has(j.status)).reverse();
  const done = S.jobs.filter((j) => FINAL.has(j.status));
  const run = active.filter((j) => j.status === "running");
  const queued = active.filter((j) => j.status !== "running");
  $("#active").replaceChildren(...run.map(runningCard), ...queued.map(queuedRow));
  $("#busy-note").hidden = !(S.macBusy && queued.length && !run.length);
  $("#history").replaceChildren(...done.map(historyItem));
  $("#history-empty").hidden = done.length > 0;
  $("#history-count").textContent = done.length ? t("count", { n: done.length }) : "";
  const pill = $("#mac-state");
  pill.textContent = active.length ? t("busy_n", { n: active.length }) : t("idle");
  pill.classList.toggle("run", active.length > 0);
  const badge = $("#tab-badge");
  badge.hidden = !active.length;
  badge.textContent = active.length;
  if (S.selected) {
    const j = S.jobs.find((x) => x.id === S.selected);
    if (j && FINAL.has(j.status) && (!S.detail || S.detail.id !== j.id || S.detail.status !== j.status)) loadDetail(j.id);
    if (!j) { S.selected = null; S.detail = null; $("#viewer").hidden = true; }
  }
  tick();
}
function runningCard(j) {
  const p = j.progress || {};
  const steps = p.steps || 0;
  const meter = steps
    ? el("div", { class: "meter", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": steps, "aria-valuenow": p.step || 0 },
      Array.from({ length: steps }, (_, i) => el("i", { class: i < (p.step || 0) - 1 ? "on" : i === (p.step || 0) - 1 ? "now" : "" })))
    : el("div", { class: "meter flow", role: "progressbar" }, el("b", { "data-flow": j.id, style: "width:0%" }));
  return el("article", { class: "running", "data-job": j.id, "aria-live": "polite" },
    el("div", { class: "head" }, el("span", { class: "what", text: `${kindName(j.kind)}${t("sep")}${j.title || ""}` }),
      el("span", { class: "pill run", text: j.cancel_requested ? t("cancelling") : t("running") })),
    el("div", { class: "clock" }, el("span", { "data-clock": j.started || "" }, clock(Date.now() / 1000 - (j.started || Date.now() / 1000))),
      p.estimate_s ? el("small", { text: t("elapsed_of", { t: dur(p.estimate_s) }) }) : null),
    meter,
    el("div", { class: "line", text: [steps ? t("step", { k: p.step, n: steps }) : p.detail || t("loading"),
      (j.jobs || []).length > 1 && p.job ? t("doing", { j: p.job }) : null].filter(Boolean).join("　") }),
    el("div", { class: "actions" }, el("button", { type: "button", class: "danger", "data-act": "cancel", disabled: !!j.cancel_requested,
      onclick: () => cancelJob(j.id) }, j.cancel_requested ? t("cancelling") : t("cancel"))));
}
function queuedRow(j) {
  return el("div", { class: "queued", "data-job": j.id },
    el("div", { class: "what" }, el("strong", { text: statusText(j) + "  " }), `${kindName(j.kind)}${t("sep")}${j.title || ""}`),
    el("div", { class: "actions" }, el("button", { type: "button", class: "danger", "data-act": "cancel", disabled: !!j.cancel_requested,
      onclick: () => cancelJob(j.id) }, t("cancel"))));
}
function historyItem(j) {
  const f = (j.files || [])[0];
  const media = f && mediaOf(f.file);
  let pic;
  if (f && (media === "image" || media === "video")) pic = el("img", { src: `/thumb/${j.id}/${encodeURIComponent(f.file)}.jpg`, alt: "", loading: "lazy",
    onerror: (e) => { e.target.replaceWith(document.createTextNode(media === "video" ? "▶" : "▣")); } });
  else pic = document.createTextNode(media === "audio" ? "♪" : "—");
  return el("li", {}, el("button", { type: "button", "aria-current": String(S.selected === j.id), "data-job": j.id,
    onclick: () => { S.selected = j.id; loadDetail(j.id); renderJobs(); $("#viewer").scrollIntoView({ block: "nearest" }); } },
    el("div", { class: "pic" }, pic),
    el("div", { class: "meta" }, el("div", { class: "t", text: j.title || j.id }),
      el("div", { class: "s" }, el("span", { class: "st-" + j.status, text: statusText(j) }), el("span", { text: kindName(j.kind) }),
        j.source === "mcp" ? el("span", { text: t("from_mcp") }) : null))));
}
function tick() {
  const now = Date.now() / 1000;
  document.querySelectorAll("[data-clock]").forEach((n) => { const s = Number(n.dataset.clock); if (s) n.textContent = clock(now - s); });
  document.querySelectorAll("[data-flow]").forEach((n) => {
    const j = S.jobs.find((x) => x.id === n.dataset.flow);
    const est = j && j.progress && j.progress.estimate_s;
    if (j && est && j.started) n.style.width = Math.min(95, ((now - j.started) / est) * 100).toFixed(1) + "%";
  });
}
async function cancelJob(id) {
  try { await api("POST", `/api/jobs/${id}/cancel`, {}); await refreshJobs(); } catch (e) { showError(t("error_generic", { m: e.message })); }
}

/* ---------------------------------------------------------------- viewer */
async function loadDetail(id) {
  try {
    S.detail = await api("GET", `/api/jobs/${id}`);
    renderViewer();
  } catch (e) { S.detail = null; }
}
function renderViewer() {
  const d = S.detail, v = $("#viewer");
  if (!d) { v.hidden = true; return; }
  v.hidden = false;
  const res = d.result || {};
  const outs = [];
  for (const jid of d.jobs || []) {
    const e = res[jid] || {};
    if (e.status === "done" && e.file) outs.push({ jid, e, file: e.file });
  }
  const pick = outs[0];
  let stage = null;
  if (pick) {
    const src = `/files/${d.id}/out/${encodeURIComponent(pick.file)}`;
    const media = mediaOf(pick.file);
    if (media === "video") stage = el("div", { class: "stage" }, el("video", { src, controls: true, playsinline: true, preload: "metadata" }));
    else if (media === "audio") stage = el("div", { class: "stage audio" }, el("audio", { src, controls: true, preload: "metadata" }));
    else stage = el("div", { class: "stage" }, el("img", { src, alt: d.title || "" }));
  }
  const e = pick ? pick.e : {};
  const facts = [statusText(d), kindName(d.kind), d.profile ? t(d.profile) : null,
    e.seed !== undefined ? t("seed_used", { s: e.seed }) : null, e.seconds_used ? t("took", { t: dur(e.seconds_used) }) : null,
    e.model && e.model !== "official" ? t("model_used", { m: e.model }) : null, e.video || null].filter(Boolean);
  const actions = [];
  if (pick) actions.push(el("a", { href: `/files/${d.id}/out/${encodeURIComponent(pick.file)}`, download: pick.file, "data-act": "download" }, t("download")));
  actions.push(el("button", { type: "button", class: "ghost", "data-act": "rerun-same", onclick: () => rerun(d.id, true) }, t("rerun_same")));
  actions.push(el("button", { type: "button", class: "ghost", "data-act": "rerun-new", onclick: () => rerun(d.id, false) }, t("rerun_new")));
  if (d.form && d.manifest) actions.push(el("button", { type: "button", class: "ghost", "data-act": "edit", onclick: () => editFrom(d) }, t("edit")));
  if (pick && mediaOf(pick.file) === "video") actions.push(el("button", { type: "button", class: "ghost", "data-act": "extend", onclick: () => extendFrom(d, pick.file) }, t("extend_this")));
  actions.push(el("button", { type: "button", class: "quiet", "data-act": "delete", onclick: () => removeJob(d.id) }, t("delete")));
  const warn = outs.map((o) => o.e.warning).filter(Boolean);
  v.replaceChildren(...[ // replaceChildren would print a null as the text "null"
    outs.length > 1 ? el("div", { class: "tabs" }, outs.map((o) => el("span", { class: "chip", text: o.file }))) : null,
    stage,
    el("h3", { text: d.title || d.id }),
    el("div", { class: "facts" }, facts.map((x) => el("span", { text: x }))),
    ...warn.map((w) => el("p", { class: "warning", text: w })),
    d.message ? el("p", { class: "msg", text: d.message }) : null,
    el("div", { class: "actions" }, actions),
    el("details", {}, el("summary", { text: t("details") }),
      el("pre", { text: JSON.stringify(d.manifest, null, 1) }), el("pre", { text: (d.log_tail || []).join("\n") }))].filter(Boolean));
}
async function rerun(id, same) {
  if (!mayGenerate()) { showLicense(); return; }
  try {
    const rec = await api("POST", `/api/jobs/${id}/rerun`, { same_seed: same });
    S.selected = rec.id;
    await refreshJobs();
  } catch (e) { jobRefused(e); }
}
async function removeJob(id) {
  if (!confirm(t("delete_confirm"))) return;
  try {
    await api("DELETE", `/api/jobs/${id}`);
    S.selected = null; S.detail = null; $("#viewer").hidden = true;
    await refreshJobs();
  } catch (e) { showError(t("error_generic", { m: e.message })); }
}
function editFrom(d) {
  const k = kindSpec(d.kind);
  if (!k) return;
  $("#consent").checked = false;
  S.kind = k.id;
  const f = form(), src = d.form || {};
  Object.assign(f, { prompt: src.prompt || "", aspect: src.aspect || f.aspect, resolution: src.resolution || f.resolution,
    seed: src.seed === null || src.seed === undefined ? "" : String(src.seed), size: src.size || f.size, profile: d.profile || "preview" });
  if (src.seconds) { f.seconds = src.seconds; f.seconds_opt = src.seconds; }
  if (src.lead_in === false) f.lead_in = false;
  if (src.model) S.model = src.model;
  for (const spec of k.files) S.files[k.id + ":" + spec.f] = jobFiles(d, spec);
  setView("compose");
  renderForm();
}
// A form field's files as the copies a job keeps in its inputs/ (a sent upload is gone from the staging area)
function jobFiles(d, spec) {
  const job = (d.manifest && d.manifest.jobs && d.manifest.jobs[0]) || {};
  const vals = [].concat(job[spec.f] || []).filter((x) => typeof x === "string" && x.startsWith("inputs/"));
  return vals.map((p) => {
    const name = p.slice(7);
    return { name, media: mediaOf(name), ref: { job: d.id, input: name } };
  });
}
function extendFrom(d, file) {
  $("#consent").checked = false;
  S.kind = "extend";
  const f = form();
  f.prompt = f.prompt || "";
  S.files["extend:extend"] = [{ name: file, media: "video", ref: { job: d.id, file } }];
  setView("compose");
  renderForm();
  $("#prompt").focus();
}

/* ---------------------------------------------------------------- shell */
function setView(v) {
  S.view = v;
  $(".layout").dataset.view = v;
  document.querySelectorAll(".tabbar button").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
}
function applyLang() {
  document.documentElement.lang = S.lang === "en" ? "en" : "zh-Hant";
  document.querySelectorAll("[data-t]").forEach((n) => { n.textContent = t(n.dataset.t); });
  $("#lang-btn").textContent = t("lang_btn");
  renderForm();
  renderJobs();
  if (S.detail) renderViewer();
}
function phoneDialog() {
  const body = $("#phone-body");
  if (S.lanUrl) {
    body.replaceChildren(el("p", { text: t("phone_lan") }), el("img", { class: "qr", src: "/api/qr.svg", alt: "QR" }),
      el("p", { class: "mono-url", text: S.lanUrl }));
  } else if (S.lan) {
    body.replaceChildren(el("p", { text: t("phone_remote") }));
  } else {
    body.replaceChildren(el("p", { text: t("phone_local") }), el("pre", { text: "sh h3mac.sh ui --lan" }));
  }
  $("#phone-dialog").showModal();
}
function connectEvents() {
  let es;
  try { es = new EventSource("/api/events"); } catch (e) { es = null; }
  if (!es) { setInterval(refreshJobs, 2000); return; }
  es.addEventListener("jobs", (e) => { const d = JSON.parse(e.data); setJobs(d.jobs, d.mac_busy); });
  es.onerror = () => { /* the browser reconnects on its own */ };
}

async function main() {
  $("#job-form").addEventListener("submit", submit);
  $("#consent").addEventListener("change", (e) => { S.consent = e.target.checked; changed(); });
  $("#lang-btn").addEventListener("click", () => {
    S.lang = S.lang === "en" ? "zh-TW" : "en";
    try { localStorage.setItem("h3-lang", S.lang); } catch (e) { /* private mode */ }
    applyLang();
  });
  $("#phone-btn").addEventListener("click", phoneDialog);
  document.querySelectorAll(".tabbar button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  wireLicense();
  setView("compose");
  const st = await api("GET", "/api/state");
  S.license = st.license; S.caps = st.caps; S.lan = st.lan; S.lanUrl = st.lan_url; S.macBusy = st.mac_busy;
  $("#license-link").href = st.license.url;
  applyLang();
  await refreshJobs();
  connectEvents();
  setInterval(tick, 1000);
  if (!S.license.accepted) showLicense();
}
main().catch((e) => showError(t("error_generic", { m: e.message })));
