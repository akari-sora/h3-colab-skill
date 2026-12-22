# -*- coding: utf-8 -*-
"""Model licence step: nothing is downloaded or built before the MiniMax H3 Community License is accepted.

h3mac.py setup, h3local.py setup, h3run.py run (Colab) and the Mac weight builders call ensure() first. It shows the
licence's key terms (the territories it excludes, section V.4 on outputs, the AI-generated label and the rest of
points()), takes the user's acceptance and records the sha256 of the licence text that was shown. Acceptance is, in
this order:
  - a record for the pinned text from an earlier run that says how and when (one line, nothing asked);
  - --accept-license (an agent passes it only after showing the user these terms and getting a yes);
  - H3MAC_ACCEPT_LICENSE=1 (or MINIMAX_H3_ACCEPT_LICENSE=1) for services and CI; the record says so;
  - an existing install: weights or stores from before this step. The terms are printed once and the record is
    marked "existing-install"; nothing is blocked;
  - "accept" typed at a terminal.
Anything else, on a fresh install, stops with exit code 65 before any download. A record for other licence text
(MiniMax changed the terms) does not count: the user accepts again. Offline, the flag, the switch, an existing
install or a terminal still work: the built-in key terms and the licence URL are printed and the record says
"file": null. Where the record cannot be written (a read-only ~/.config), the flag, the switch and an existing install
go on with a warning and a record for this run only; a person at a terminal is stopped with exit code 65 before
reading the terms.

An "existing-install" record means that nobody was asked. It is enough to go on, everywhere, and it never replaces a
yes. The flag or the switch replaces it; when that is not possible (a text with another sha256, a folder that cannot
be written) the run says so in one line and goes on with the record it has. Only setup asks a person who has such a
record, and only when no install is found any more.

One record per user, shared with the engine's own gate (minimax_h3_mlx/license_gate.py): MINIMAX_H3_LICENSE_RECORD,
else $XDG_CONFIG_HOME (or ~/.config)/minimax-h3-mlx/license-accepted.json. A record an older skill wrote at
~/h3/license-accepted.json (H3MAC_HOME) is read once and moved there; nothing writes the old place any more.
A user interface uses standing(), accept(via) and points(lang). Standard library only.
"""
import atexit
import contextlib
import datetime
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows, where h3run.py and h3local.py run too
    fcntl = None

NAME = "MiniMax H3 Community License Agreement"
REPO = "MiniMaxAI/MiniMax-H3"
REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
SHA256 = "59b99642b95ea21630e311198ddbfffbfe05aadba0c2f5d884cbdf4efcc90f44"
SIZE = 17604
URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/LICENSE"
PAGE = f"https://huggingface.co/{REPO}/blob/{REVISION}/LICENSE"
RECORD_ENV = "MINIMAX_H3_LICENSE_RECORD"
ACCEPT_ENVS = ("H3MAC_ACCEPT_LICENSE", "MINIMAX_H3_ACCEPT_LICENSE")
REFUSED = 65
ACCEPT_WORDS = {"accept"}  # what the prompt asks for, nothing looser
_TRUE = {"1", "true", "yes", "y", "on", "accepted"}  # the engine's gate takes the same values
_LOCK = threading.Lock()  # the web UI answers requests in threads
UNASKED = "existing-install"  # the via of a record made without asking anybody
_not_replaced = {}  # such records a yes could not replace in this process: path -> why

POINTS = {
    "zh-TW": [
        "適用地區：授權只在 Applicable Territory 內有效，也就是全世界扣掉歐盟、英國、南韓、美國（第 I.3、I.5、II 條）。",
        "產出（第 V.4 條）：不得在適用地區以外使用、重製、修改、散布或展示 MiniMax H3 Works 或它們的產出（Outputs）。",
        "AI 生成標示（可接受使用政策第 12 條）：在任何公開場合分享的內容，必須清楚、顯著地標明是機器生成；"
        "授權也鼓勵在檔案裡加上 AI 生成標記（第 III.3.b 條）。",
        "不得冒充他人（可接受使用政策第 13 條）：沒有本人同意、授權或合法權利，不得用來冒充他人，例如別人的臉或聲音。",
        "商業產品標示「MiniMax H3」（第 IV.2 條）；年營收超過 2,000 萬美元（第 IV.1 條）：使用 MiniMax H3 或 "
        "MiniMax H3 Works（含衍生模型）的商業產品或服務，介面上要顯著標示「MiniMax H3」。商業產品和服務的年營"
        "收超過 2,000 萬美元（或等值的其他貨幣）時，必須另外事先取得 MiniMax 的書面授權（聯絡 api@minimax.io）。",
        "你讓誰使用（第 III.1、V.2 條）：把 MiniMax H3 Works 或包含它們的產品、服務給別人用之前，要先用可執行、"
        "至少和第 V 條及 Exhibit A 一樣嚴格的條款約束每一位接收者或使用者，並告知這些限制適用。凡是收到 "
        "MiniMax H3 Works，或使用你的相關產品、服務的第三方，都必須給他們一份這份授權合約。",
        "讓別人用它生成的產品或服務（第 V.5 條）：提供給任何第三方的產品、服務或 Hosted Service，只要能用 "
        "MiniMax H3 或任何衍生模型生成產出，在開放之前和整個營運期間，必須實施、維持、測試並定期檢討合理且相稱"
        "的技術與組織防護措施，用來防止和減輕違反第 V 條或 Exhibit A 的存取、使用和產出；不得明知而停用、實質"
        "削弱這些措施或容許繞過；必須維持一個合理可及的管道讓人舉報疑似違規。收到善意舉報或實際得知違規時，必"
        "須盡快調查，並在能控制的範圍內採取合理步驟制止或減輕。",
        "你交給別人的檔案（第 III.2、III.4 條）：改過的檔案必須有顯著的聲明，說明你改過。散布給第三方時（透過 "
        "Hosted Services 的除外），必須附上「NOTICE」文字檔，內容是：「MiniMax H3 is licensed under the "
        "MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.」",
        "不得改進其他模型（第 V.3 條）：不得用 MiniMax H3 Works 或它們的產出改進其他 AI 模型（MiniMax H3 和它"
        "的衍生模型除外）。",
        "其他用途限制（Exhibit A）：可接受使用政策的其餘條款也都適用，例如不得違法或侵權、不得傷害未成年人、不得散布不實資訊影響選舉、"
        "不得製造假評論或假互動、不得騷擾他人、不得做高風險的自動化決策、不得用於軍事。",
    ],
    "zh-CN": [
        "适用地区：许可只在 Applicable Territory 内有效，也就是全世界除去欧盟、英国、韩国、美国（第 I.3、I.5、II 条）。",
        "产出（第 V.4 条）：不得在适用地区以外使用、复制、修改、分发或展示 MiniMax H3 Works 或它们的产出（Outputs）。",
        "AI 生成标注（可接受使用政策第 12 条）：在任何公开场合分享的内容，必须清楚、显著地标明是机器生成；"
        "许可也鼓励在文件里加上 AI 生成标记（第 III.3.b 条）。",
        "不得冒充他人（可接受使用政策第 13 条）：没有本人同意、授权或合法权利，不得用来冒充他人，例如别人的脸或声音。",
        "商业产品标注“MiniMax H3”（第 IV.2 条）；年营收超过 2,000 万美元（第 IV.1 条）：使用 MiniMax H3 或 "
        "MiniMax H3 Works（含衍生模型）的商业产品或服务，界面上要显著标注“MiniMax H3”。商业产品和服务的年营收"
        "超过 2,000 万美元（或等值的其他货币）时，必须另外事先取得 MiniMax 的书面授权（联系 api@minimax.io）。",
        "你让谁使用（第 III.1、V.2 条）：把 MiniMax H3 Works 或包含它们的产品、服务给别人用之前，要先用可执行、"
        "至少和第 V 条及 Exhibit A 一样严格的条款约束每一位接收者或用户，并告知这些限制适用。凡是收到 MiniMax "
        "H3 Works，或使用你的相关产品、服务的第三方，都必须给他们一份这份许可协议。",
        "让别人用它生成的产品或服务（第 V.5 条）：提供给任何第三方的产品、服务或 Hosted Service，只要能用 "
        "MiniMax H3 或任何衍生模型生成产出，在开放之前和整个运营期间，必须实施、维持、测试并定期检查合理且相称"
        "的技术与组织防护措施，用来防止和减轻违反第 V 条或 Exhibit A 的访问、使用和产出；不得明知而停用、实质"
        "削弱这些措施或容许绕过；必须维持一个合理可及的渠道让人举报疑似违规。收到善意举报或实际得知违规时，必"
        "须尽快调查，并在能控制的范围内采取合理步骤制止或减轻。",
        "你交给别人的文件（第 III.2、III.4 条）：改过的文件必须有显著的声明，说明你改过。分发给第三方时（通过 "
        "Hosted Services 的除外），必须附上“NOTICE”文本文件，内容是：“MiniMax H3 is licensed under the "
        "MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.”",
        "不得改进其他模型（第 V.3 条）：不得用 MiniMax H3 Works 或它们的产出改进其他 AI 模型（MiniMax H3 和它"
        "的衍生模型除外）。",
        "其他用途限制（Exhibit A）：可接受使用政策的其余条款也都适用，例如不得违法或侵权、不得伤害未成年人、不得散布不实信息影响选举、"
        "不得制造假评论或假互动、不得骚扰他人、不得做高风险的自动化决策、不得用于军事。",
    ],
    "en": [
        "Territory: the licence applies only in its Applicable Territory, which is worldwide except the EU, the UK, "
        "the Republic of Korea and the USA (sections I.3, I.5, II).",
        "Outputs (section V.4): no use, reproduction, modification, distribution or display of the MiniMax H3 Works "
        "or their Outputs outside the Applicable Territory.",
        "AI-generated label (Acceptable Use Policy item 12): content shared in public must be clearly and prominently "
        "disclosed as machine-generated; the licence also encourages an AI-generated mark in the file (III.3.b).",
        "No impersonation (Acceptable Use Policy item 13): do not impersonate another person, for example their face "
        "or voice, without that person's consent, authorization or lawful right.",
        "\"MiniMax H3\" on a commercial product (section IV.2); revenue above US$20 million (section IV.1): a "
        "commercial product or service that uses MiniMax H3 or the MiniMax H3 Works (Model Derivatives "
        "included) shows \"MiniMax H3\" prominently in its user interface. \"You shall obtain a separate, prior "
        "written authorization from MiniMax by contacting api@minimax.io […] if your commercial products and "
        "services generate more than 20 million US dollars (or equivalent in other currencies) in yearly "
        "revenue.\"",
        "People you give access to (sections III.1, V.2): before giving anyone access to the Works or to a "
        "product or service that includes them, bind each recipient or user to enforceable terms at least as "
        "protective as section V and Exhibit A, and tell them those restrictions apply. \"You must provide a "
        "copy of this Agreement to all such Third Parties who receive the MiniMax H3 Works or use your "
        "products or services related thereto.\"",
        "A product or service others generate with (section V.5): \"If you provide or make available to any "
        "Third Party a product, service, or Hosted Service that permits the generation of Outputs using "
        "MiniMax H3 or any Model Derivative, you must, before making that product or service available and "
        "throughout its operation, implement, maintain, test, and periodically review reasonable and "
        "proportionate technical and organizational safeguards designed to prevent and mitigate access, uses, "
        "and Outputs that violate this Section V or Exhibit A\". \"You must not knowingly disable, materially "
        "weaken, or permit the circumvention of those safeguards. You must maintain a reasonably accessible "
        "mechanism for reporting suspected violations.\" After a good-faith report or actual knowledge of a "
        "violation, \"you must promptly investigate and take reasonable steps within your control to stop or "
        "mitigate the violation\".",
        "Files you pass on (sections III.2, III.4): \"You must cause any modified files to carry prominent "
        "notices stating that you have modified such files\", and \"All distributions to Third Parties (other "
        "than through Hosted Services) must be accompanied by a 'NOTICE' text file containing the following "
        "notice: 'MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 "
        "MiniMax. All Rights Reserved.'\"",
        "No improving other models (section V.3): the Works and their Outputs may not be used to improve any "
        "other AI model (other than MiniMax H3 or its Model Derivatives).",
        "Other uses (Exhibit A): the rest of the Acceptable Use Policy applies too, for example: no unlawful or infringing use, "
        "no harm to minors, no false information to influence elections, no fake reviews or engagement, no "
        "harassment, no high-risk automated decisions, no military use.",
    ],
    "ja": [
        "適用地域：ライセンスは Applicable Territory（全世界から EU、英国、韓国、米国を除いた地域）でのみ有効です"
        "（第 I.3、I.5、II 条）。",
        "出力（第 V.4 条）：適用地域の外で MiniMax H3 Works やその出力（Outputs）を使用、複製、改変、配布、表示してはいけません。",
        "AI 生成の表示（利用規定 第 12 項）：公開の場で共有するコンテンツは、機械生成であることを明確かつ目立つように示す必要があります。"
        "ファイルに AI 生成の印を入れることも推奨されています（第 III.3.b 条）。",
        "なりすまし禁止（利用規定 第 13 項）：本人の同意、許可、正当な権利なしに、他人の顔や声などでなりすましてはいけません。",
        "商用製品での「MiniMax H3」表示（第 IV.2 条）、年間売上 2,000 万米ドル超（第 IV.1 条）：MiniMax H3 ま"
        "たは MiniMax H3 Works（派生モデルを含む）を使う商用の製品やサービスは、画面に「MiniMax H3」を目立つよ"
        "うに表示します。商用の製品とサービスの年間売上が 2,000 万米ドル（または他の通貨での相当額）を超える場"
        "合は、別途、事前に MiniMax の書面による許可を得る必要があります（連絡先 api@minimax.io）。",
        "使わせる相手（第 III.1 条、第 V.2 条）：MiniMax H3 Works またはそれを含む製品やサービスを他者に使わせ"
        "る前に、第 V 条と Exhibit A と少なくとも同等に保護的で強制力のある条件で、受領者または利用者のそれぞ"
        "れを拘束し、その制限が適用されることを知らせます。MiniMax H3 Works を受け取る第三者と、関連する製品や"
        "サービスを使う第三者の全員に、このライセンス契約の写しを渡す必要があります。",
        "他者が生成に使う製品やサービス（第 V.5 条）：MiniMax H3 または派生モデルで出力を生成できる製品、サー"
        "ビス、Hosted Service を第三者に提供する場合は、提供を始める前と運用中を通じて、第 V 条または Exhibit "
        "A に違反するアクセス、使用、出力を防ぎ軽減するための、合理的で相応な技術的・組織的な安全対策を実施、"
        "維持、テストし、定期的に見直す必要があります。その対策を故意に無効にする、大きく弱める、回避を許すこ"
        "とはできません。違反の疑いを報告するための、合理的に利用しやすい窓口を維持する必要があります。善意の"
        "報告を受けたとき、または違反を実際に知ったときは、速やかに調査し、管理が及ぶ範囲で違反を止める、また"
        "は軽減する合理的な措置を取る必要があります。",
        "他者に渡すファイル（第 III.2 条、第 III.4 条）：変更したファイルには、変更したことを示す目立つ表示が"
        "必要です。第三者への配布（Hosted Services によるものを除く）には、次の文を入れた「NOTICE」テキストフ"
        "ァイルを添える必要があります：「MiniMax H3 is licensed under the MiniMax H3 Community License "
        "Agreement, Copyright © 2026 MiniMax. All Rights Reserved.」",
        "ほかのモデルの改良禁止（第 V.3 条）：MiniMax H3 Works やその出力を、ほかの AI モデル（MiniMax H3 とそ"
        "の派生モデルを除く）の改良に使ってはいけません。",
        "そのほかの利用制限（Exhibit A）：利用規定のほかの項目も適用されます。例：違法・権利侵害となる使用、未成年者への危害、選挙に影響を与える"
        "虚偽情報、偽のレビューやエンゲージメント、嫌がらせ、高リスクの自動化された意思決定、軍事目的での使用の禁止。",
    ],
}


def points(lang="zh-TW"):
    """The key terms as short lines for a screen: zh-TW, zh-CN, en or ja (anything else gets English)."""
    return list(POINTS.get(lang) or POINTS["en"])


def key_terms(text_path):
    lines = [f"模型授權 {NAME} 的重點（摘要，以英文全文為準）："]
    lines += [f"  {n}. {p}" for n, p in enumerate(points("zh-TW"), 1)]
    lines.append("Key terms in English:")
    lines += [f"  {n}. {p}" for n, p in enumerate(points("en"), 1)]
    lines.append(f"  全文（英文）／full text: {text_path or PAGE}")
    lines.append(f"  sha256 {SHA256}，出處 {PAGE}")
    return "\n".join(lines)


def record_path(env=None):
    """The acceptance record of this user: the same file the engine's gate reads."""
    env = os.environ if env is None else env
    if env.get(RECORD_ENV):
        return Path(env[RECORD_ENV]).expanduser()
    config = Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config").expanduser()
    return config / "minimax-h3-mlx" / "license-accepted.json"


def legacy_paths(env=None):
    """Where an older skill wrote the record (~/h3, or H3MAC_HOME): read once, moved, never written."""
    env = os.environ if env is None else env
    return [Path(env.get("H3MAC_HOME") or "~/h3").expanduser() / "license-accepted.json"]


def text_path(rec_path=None):
    """Where the licence text is kept when no copy sits next to the weights."""
    return Path(rec_path or record_path()).parent / f"MiniMax-H3-LICENSE-{SHA256[:12]}.txt"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    """What the file at path says about the pinned licence text, else None."""
    try:
        rec = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("sha256") == SHA256 else None


def record(path=None):
    """The record if it accepts the pinned licence text and says how and when (via, accepted_at), else None: the
    sha256 alone is public and shows nothing."""
    rec = _read(path or record_path())
    return rec if rec and rec.get("via") and rec.get("accepted_at") else None


read_record = record


def accepted(path=None):
    return record(path) is not None


def accept(via, path=None, by="", text=None, env_var=None, warn=None):
    """Write the record (atomically, mode 600) and point MINIMAX_H3_LICENSE_RECORD at it. A user interface calls it
    after the user agreed on screen, with via "ui" or "mcp". A record that cannot be written raises OSError; with
    warn (a function that takes a line) it is kept for this run only and the line says so."""
    path = Path(path or record_path())
    rec = {
        "license": NAME,
        "url": PAGE,
        "sha256": SHA256,
        "file": str(Path(text).resolve()) if text else None,
        "accepted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "via": via,
        "by": by,
        "key_terms": points("en"),
    }
    if env_var:
        rec["env_var"] = env_var
    return _keep(path, rec, warn) if warn else _write(path, rec)


@contextlib.contextmanager
def _written_beside(path, data):
    """data in a file next to path, to be renamed over it: mode 600, a name of its own (requests come in threads,
    and other runs may write too), never left behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield tmp
    finally:
        with contextlib.suppress(OSError):  # gone once it was renamed
            os.unlink(tmp)


@contextlib.contextmanager
def _locked(folder):
    """One writer at a time, the engine's gate included: the lock is on the folder itself and leaves no file. On
    Windows (no engine there), and where a file system has no locks, the write goes on without."""
    if fcntl is None:
        yield
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _write(path, rec):
    """Returns the record that counts now: one made without asking does not replace a record saved in the meantime.
    MINIMAX_H3_LICENSE_RECORD then points at it for the engine run from here."""
    path = Path(path)
    data = (json.dumps(rec, ensure_ascii=False, indent=1) + "\n").encode()
    with _written_beside(path, data) as tmp, _locked(path.parent):
        saved = record(path) if rec["via"] == UNASKED else None
        if saved is None:
            os.replace(tmp, path)
    os.environ[RECORD_ENV] = str(path)
    return saved or rec


def _writable(path):
    """Whether a record could be written at path: asked before a person reads the terms and types accept."""
    try:
        if path.is_dir():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        return False


def _keep(path, rec, warn):
    """_write, or where that folder cannot be written: a private temporary file for this run, which
    MINIMAX_H3_LICENSE_RECORD hands to the engine's own check. The next run starts without a record."""
    try:
        return _write(path, rec)
    except OSError as e:
        warn(f"⚠️ 授權紀錄寫不進 {path}（{type(e).__name__}）：這次照樣繼續，下次會再問。"
             f"把 {RECORD_ENV} 設成可以寫的檔案路徑就會記住")
    try:
        folder = tempfile.mkdtemp(prefix="h3-licence-")
        atexit.register(shutil.rmtree, folder, ignore_errors=True)
        return _write(Path(folder) / "license-accepted.json", rec)
    except OSError:
        return rec


accept_record = accept   # ensure() has a parameter named accept


def _older_record(rpath, env, say):
    """An older skill's record, moved to the shared place so that it counts; else None."""
    for old in legacy_paths(env):
        rec = _read(old) if old != rpath else None
        if rec is None:
            continue
        moved = dict(rec, moved_from=str(old))
        method = moved.pop("method", None)  # the older key
        moved["via"] = moved.get("via") or method
        if moved["via"] and moved.get("accepted_at"):
            rec = _keep(rpath, moved, say)
            if record(rpath):
                say(f"   模型授權紀錄從舊位置 {old} 搬到 {rpath}（舊檔留著，不再寫入）")
            return rec
    return None


def _log(line):
    print(line, file=sys.stderr, flush=True)


def standing(by="", env=None, say=_log):
    """The acceptance that counts without asking anyone: the record, else an older skill's record, else a service
    switch (its terms are printed once and the record says env). None: somebody has to accept. For the web UI and the
    MCP server; say prints to stderr, because the MCP server's stdout carries only its protocol."""
    env = os.environ if env is None else env
    with _LOCK:
        rpath = record_path(env)
        rec = record(rpath) or _older_record(rpath, env, say)
        switch = env_accepts(env)
        if switch and (rec is None or rec["via"] == UNASKED):  # a user agreed, not only "it was here"
            text = text_path(rpath) if _have_text(text_path(rpath)) else None
            say(key_terms(text))
            say(f"   以 {switch}=1 同意（給服務與 CI 用；使用者已同意過這些條款）")
            rec = accept("env", rpath, by, text, switch, warn=say)
        return rec


def env_accepts(env=None):
    """The name of the switch that accepts (H3MAC_ACCEPT_LICENSE=1 or MINIMAX_H3_ACCEPT_LICENSE=1), else None."""
    env = os.environ if env is None else env
    return next((v for v in ACCEPT_ENVS if env.get(v, "").strip().lower() in _TRUE), None)


def _have_text(path):
    try:
        return path.is_file() and path.stat().st_size == SIZE and sha256_file(path) == SHA256
    except OSError:
        return False


def _download(opener=None):
    with (opener or urllib.request.urlopen)(URL, timeout=60) as r:
        data = r.read(SIZE + 1)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"sha256 不符（{hashlib.sha256(data).hexdigest()[:12]}…）")
    return data


def _keep_text(path, data):
    with _written_beside(path, data) as tmp:
        os.replace(tmp, path)


def _tty(stream):
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def refuse(message):
    print(message, flush=True)
    sys.exit(REFUSED)


def ensure(rec_path=None, license_path=None, accept=False, existing=False, by="h3-colab-skill setup",
           stdin=None, say=print, opener=None, env=None, ask=False):
    """Accepted -> the record (and MINIMAX_H3_LICENSE_RECORD set for the engine); a fresh install nobody accepted
    for -> exit 65. existing: weights or stores are already there (an install from before this step). ask (setup):
    with an existing-install record and no install left, a person at a terminal is asked."""
    env = os.environ if env is None else env
    rpath = Path(rec_path) if rec_path else record_path(env)
    stdin = sys.stdin if stdin is None else stdin
    rec = record(rpath)
    if rec is not None:
        os.environ[RECORD_ENV] = str(rpath)
    else:
        rec = _older_record(rpath, env, say)
    switch = env_accepts(env)
    unasked = rec is not None and rec["via"] == UNASKED  # nobody was asked: a yes replaces it
    replacing = unasked and bool(accept or switch)
    asking = unasked and ask and not existing and _tty(stdin) and _writable(rpath)
    if rec is not None and not (replacing or asking):
        say(f"✅ 模型授權：{rec['accepted_at']} 起有紀錄（{rec['via']}），sha256 {SHA256[:12]}…，紀錄 {rpath}")
        return rec

    def go_on(why):  # the record that is there is enough; not tried again in this process
        _not_replaced[rpath] = why
        say(f"⚠️ 這次的同意沒有記下來（{why}）；照原本的 {UNASKED} 紀錄繼續：{rpath}")
        return rec

    if replacing and rpath in _not_replaced:
        return go_on(_not_replaced[rpath])
    if replacing and not _writable(rpath):
        return go_on(f"寫不進去，把 {RECORD_ENV} 設成可以寫的檔案路徑就會記住")
    unwritable = (f"❌ 授權紀錄寫不進 {rpath}，什麼都沒下載。把 {RECORD_ENV} 設成可以寫的檔案路徑，再跑一次")
    if not (accept or switch or existing) and _tty(stdin) and not _writable(rpath):
        refuse(unwritable)
    lpath = Path(license_path) if license_path else text_path(rpath)
    if not _have_text(lpath):
        say(f"   下載授權全文 {URL}")
        try:
            data = _download(opener)
        except Exception as e:  # offline or a proxy; a different file (ValueError) always stops
            if replacing and isinstance(e, ValueError):
                return go_on("下載到的不是這份授權全文")
            if not (accept or switch or existing or _tty(stdin)) or (isinstance(e, ValueError) and not existing):
                refuse(f"❌ 讀不到模型授權全文（{type(e).__name__}: {e}），什麼都沒下載。網路通了再跑一次同一個指令，"
                       f"或先把 {PAGE} 存成 {lpath}")
            say(f"   讀不到授權全文（{type(e).__name__}），下面是內建的重點；全文在 {PAGE}")
            lpath = None
        else:
            try:
                _keep_text(lpath, data)
            except OSError as e:
                say(f"   授權全文存不進 {lpath}（{type(e).__name__}），下面是內建的重點；全文在 {PAGE}")
                if lpath.parent == rpath.parent:  # the record goes there too
                    say(f"   把 {RECORD_ENV} 設成可以寫的檔案路徑，全文和同意紀錄就會存在那裡")
                lpath = None
    say(key_terms(lpath))
    if accept:
        via = "flag"
    elif switch:
        via = "env"
        say(f"   以 {switch}=1 同意（給服務與 CI 用；使用者已同意過這些條款）")
    elif existing:
        via = UNASKED
        say("   這台已經有權重或 store（之前裝的）：照樣繼續，不擋；紀錄記為 existing-install。")
    elif _tty(stdin):
        say("輸入 accept 表示同意以上條款與授權全文並繼續，輸入其他內容就停止：")
        if stdin.readline().strip().lower() not in ACCEPT_WORDS:
            refuse("❌ 沒有同意模型授權，什麼都沒下載")
        via = "tty"
    else:
        refuse("❌ 還沒同意模型授權，什麼都沒下載。先把上面的重點給使用者看，使用者同意後再加 --accept-license 跑一次 "
               "同一個指令；服務或 CI 設 H3MAC_ACCEPT_LICENSE=1；或在終端機直接跑，輸入 accept")
    try:
        rec = accept_record(via, rpath, by, lpath, switch if via == "env" else None, warn=None if via == "tty" else say)
    except OSError:
        refuse(unwritable)
    if rec["via"] != via:  # another run saved a yes meanwhile
        say(f"✅ 模型授權：另一個執行剛記下同意（{rec['via']}），沿用它，紀錄 {rpath}")
        return rec
    done = "重點已印出，沒有另外詢問" if via == UNASKED else "已同意"
    say(f"✅ 模型授權：{done}（{via}），sha256 {SHA256}" + (f" 記在 {rpath}" if record(rpath) else ""))
    return rec

