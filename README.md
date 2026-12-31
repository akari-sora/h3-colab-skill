# H3 多模態生成 Skill（Apple Silicon、Colab GPU、ComfyUI）

**在 Mac 上使用 MLX**　請先看 [Mac 安裝與空間需求](localguide.md#mac-mlx)。裝好後可以用[瀏覽器介面](docs/ui.md)操作（手機也能開），或讓 Claude Code、Codex 經 [MCP](docs/mcp.md) 直接呼叫。這個 fork 的 `mac-mlx` 分支包含 Mac 後端，以下 Colab 安裝連結指向上游專案。

**Mac 這一版（引擎 v0.4.0）**
- **臉乾淨了**：純文字的 preview 走新的快速路徑。上一版會在臉上留下像痣的小黑點或深色筆畫；最容易出現小黑點的場景（明亮的店裡）現在 480P 的沒有，後來做的 12 支有人的片子裡，有一支臉頰上有一顆小點。聲音底下的轟聲也沒有了。480P 和 720P、5～10 秒、直式橫式都能用（720P 沒有 21:9；720P 10 秒看過一支，臉乾淨）。
- **台詞不會燒成字幕**：有人說話的 preview，純文字 5～5.5 秒的和只有首格圖片、5.5 秒以內的，畫面用的提示詞會自動拿掉說出口的話。純文字原本 14 支有 9 支出現字幕，現在 0 支。其他片段照舊，還是可能有字幕。
- **只有首格圖片的片段走三步**：5.5 秒以內，比四步快；更長的、有尾格的走四步。第一步都在小畫布上畫。
- **延伸的接點不會閃**：開頭 1.5 秒會從原片最後一格的亮度和顏色慢慢過渡。
- **鏡頭固定的參考生成、延伸、鎖音，主角不再往旁邊滑**：改用 Ref2V Turbo v1.0 768p。九組對照裡，最大位移從 150～863 px 降到 0.4～19 px（要求運鏡的和 15 秒的沒有比較過）。
- **先講時間再開始**：估計照實測算，24 GB 的 M6 和 256 GB 的 M5 Ultra 各有自己的數字；其他晶片照 M6 算，並註明沒有量過。
- 寫錯的欄位名會直接被擋下，整批不開始（以前會默默略過）。
- **可以換社群模型**（選用）：`setup --model v3` 從作者的頁面下載 Singularity V3 和兩個文字編碼器，在你的 Mac 轉好；工作裡寫 `"model": "v3"`，影片、配音和圖片就都用它。[做法、差別和還沒測的部分](localguide.md#model-sets)。

| preview，整段含載入 | M6 24 GB | M5 Ultra 256 GB |
|---|---:|---:|
| 純文字，480P、5 秒 | 132 秒 | 27.7 秒 |
| 純文字，480P、10 秒 | 346 秒 | 70 秒 |
| 純文字，720P、5 秒 | 427 秒 | 85 秒 |
| 從圖片開始，480P、5 秒 | 154 秒 | 35 秒 |
| 從圖片開始，480P、5 秒，有人說話 | 174 秒 | 41 秒 |

第一列是[引擎實測](https://github.com/akari-sora/minimax-h3-mac/blob/mac-m6/docs/first-video.zh-TW.md)的狐狸影片，不開 profiler，先暖機一次、再測三次取中位數；其他列沒有重複測三次，只當參考。
480P、5 秒的純文字比上一版慢，換到的是乾淨的臉和聲音。只想快點看構圖時，工作裡寫 `"quick": true` 就用上一版的做法：84.5 秒和 19.1 秒（同一輪量的）。
要固定步數，就在純文字的工作裡寫 `"steps"`：2、4 或 8；[差在哪、多花多少時間](localguide.md#steps)。

- **有損的部分**：preview 的成片和四步不同；W8A8 的 DiT 和 int8 影片解碼不是逐位相同。`H3MAC_FAST_PATH=0` 全部關掉，回到最早的四步（參考生成的 LoRA 另外用 `H3MAC_REF_TURBO=v0.1` 換回去）。
- **以前裝過的人再跑一次 `setup`**：會更新引擎，並多下載兩個 Turbo LoRA（共 3.9 GB）、在這台轉好。沒有它們也能用，會自動改用舊做法並說明；[用在哪、怎麼略過](localguide.md#turbo-loras)。

做法、品質比較和其他尺寸的時間見[指南](localguide.md#fast-path)。

## Colab GPU

讓 Claude、Codex（ChatGPT 桌面版）、Hermes 這類 AI，**在你自己的 Google Colab GPU 上**用 MiniMax H3 生成：

- 🖼 **圖片**：文生圖；或拿最多 8 張圖編輯（換表情、換衣服、換畫風、把人放進場景）
- 🎬 **影片**：角色照＋場景圖＋聲音當參考，生成會說話的影片；頭尾格；純文字
- 🧵 **延伸**：接著上一段往下演，自動接回原片
- 🎙 **配音（TTS）**：照描述設計聲音，或拿一段聲音當音色參考說新台詞

AI 負責理解需求、寫提示詞、整理工作清單、檢查成果；生成全部在 Colab 上跑。
**你的電腦不需要顯示卡**，AI 本身不會畫圖也沒關係（例如 Claude 也能把整套分鏡畫完）。

和 [minimax-h3-colab](https://github.com/dseditor/minimax-h3-colab) 的差別：那邊是**打開 Colab 網頁自己按**；這個是**裝在 AI 底下、完全自動**，AI 自己開機、送工作、收檔案、關機。生成只需要 ComfyUI，不用另外裝別的程式。

---

## 一行安裝（貼給你的 AI）

```text
請照 https://github.com/dseditor/h3-colab-skill/blob/main/INSTALL_FOR_AGENTS.md 幫我安裝 h3-multimodal-colab 這個 skill：開始之前先跟我說明它會做什麼、要什麼訂閱、何時要登入，我同意後再安裝。
```

更新到最新版（已經裝過的人）：

```text
請到 https://github.com/dseditor/h3-colab-skill 抓最新版，重新執行 install 腳本更新 h3-multimodal-colab 這個 skill（不用重新登入），更新完告訴我版本差異。
```

AI 會先跟你說明，你同意才安裝。接著問你兩件事（不回答就用預設）：
**要不要安裝生圖**（預設不裝，已經有別的生圖工具就不需要；裝了每次開機多下載約 10 GB），
以及**要不要用更快的 G4**（預設 L4；選 G4 的話影片預設 720P，L4 預設 480P）。
一次要生兩支以上的影片時，AI 會先跟你確認解析度、直式或橫式、秒數，確認後才開始。安裝完只需要**登入一次**：AI 給你一個 Google 網址，用有 AI Pro 的帳號登入、按允許，把畫面上的授權碼貼回對話。

## 有顯示卡？也可以在自己電腦上跑

裝好 **ComfyUI Desktop**（https://comfy.org/download）、有 16 GB 以上的 NVIDIA 顯示卡，就可以改成**本地版**：
不用 Colab、不用登入、不用等 GPU，模型只下載一次（放在 `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Shared\models`，ComfyUI Desktop 所有安裝共用的那一個，不放在單一安裝裡，免得下載兩次），影片預設 480P。
AI 開始時會問你要用 Colab 還是本地。完整說明：**[localguide.md](localguide.md)**。

**Apple Silicon Mac**（M 系列、24 GB 以上統一記憶體）也能在本機跑：用 MLX 引擎，不用 ComfyUI、不用先裝任何東西（`sh scripts/h3mac.sh setup`），
做**參考生成（圖片、影片、聲音）、延伸、純文字與頭尾格影片、配音（TTS）、鎖音（畫面照一段錄音對嘴）與圖片（P-Image-OSS 文生圖與改圖）**。
`sh scripts/h3mac.sh caps` 會列出這台裝好、能做的類型；setup 共下載約 205 GB，裝好約 290 GB（再跑 `sh scripts/h3mac.sh slim --yes` 刪掉只有轉檔時才讀的檔案，剩約 227 GB）；其中包括在這台轉好的配音用 4-bit 權重（約 25 GB）、兩份 W8A8 權重（各約 19 GB）與 P-Image-OSS（約 15 GB）。
請在 `h3-multimodal-colab/` 目錄執行上述指令，詳見 [Mac 版指南](localguide.md#mac-mlx)。

**模型授權**：三條路（Colab 的第一次 `run`、兩種本地版的第一次 `setup`）都會先印 MiniMax H3 Community License 的重點，
你同意了才下載模型（[義務摘要](#模型授權的義務)）。AI 代你操作時，會先把這幾點告訴你，你同意後它才加
`--accept-license`；服務或 CI 用 `H3MAC_ACCEPT_LICENSE=1`。已經裝好的舊安裝不會被擋，只印一次重點。同意過的授權 sha256
記在 `~/.config/minimax-h3-mlx/license-accepted.json`，之後不再問。

## 需要什麼

| | |
|---|---|
| 訂閱 | **Google AI Pro**（附 Colab 運算單元，約 400 點／月）。只有 Plus 不夠 |
| 這台電腦 | Windows／macOS／Linux 都可以；會裝 `uv`、Python 3.12 與 Google 的 `google-colab-cli`（獨立環境） |
| AI | 能在你電腦上執行指令的桌面版 AI：Claude Code／Claude 桌面版、Codex（ChatGPT 桌面版）、Hermes… |

| GPU | 相當於 | 每小時 | 400 點約可用 |
|---|---|---|---|
| **L4** | RTX 4060 | 約 1.5 點 | 將近 300 小時 |
| **G4** | RTX Pro 6000 | 約 11 點 | 約 30 小時 |

每次開機要在 Colab 上裝環境＋下載約 50–60 GB 模型。**L4 實測（2026-11-04）**：

| 步驟 | 時間 |
|---|---|
| 開機＋上傳素材 | 約 1 分鐘 |
| 安裝 ComfyUI 與節點 | 不到 40 秒 |
| 下載模型（含生圖約 60 GB）＋啟動 | 約 3.5 分鐘 |
| 圖片：2 張參考圖編輯、2K（含第一次載入模型） | 112 秒 |
| 影片：參考生成 5 秒 480P | 160 秒 |
| 配音：6 秒，參考聲音的音色 | 17 秒 |
| **整批合計（開機到關機）** | **10.1 分鐘，約 0.5 點** |
（上表是**同時測試三種工作**的一次實測，不是每次都要三種都做。）
要做的東西**合在一批送**比較省：分鏡圖、影片、配音可以在同一次開機裡做完（後面的工作可以用 `@id` 接前面的成品）；只要一支影片也可以只送一支。

## 它怎麼保護你的點數

- 開機前先查剩餘運算單元，不到 5 點不開。
- GPU 只接受 L4／G4／A100／H100（Colab CLI 打錯字會默默開成 A100）。
- 每批有時間上限（預設 120 分鐘）。
- 做完先把 GPU **留 15 分鐘**等你決定（模型都在上面，接著做不用重新下載）；AI 會問你要不要保留。
  沒有回答也沒關係：電腦上有一個獨立的計時器，**15 分鐘沒有新工作就自動關機**，對話結束了也照樣會關。
- 中途失敗或被中斷的批次**馬上關機**；最後再檢查帳號上有沒有殘留的機器。

## 檔案

```
h3-multimodal-colab/          ← 裝進 AI 的 skill
  SKILL.md                    流程與判準（影片模式、動作強度、TTS…）
  scripts/h3run.py            本機：檢查、開機、上傳、監看、下載、關機
  scripts/h3local.py          本地版：用 ComfyUI Desktop 生成（見 localguide.md）
  scripts/h3mac.sh, h3mac.py  Apple Silicon Mac 版：用 MLX 生成影片（見 localguide.md 的 Mac 一節）
  scripts/h3license.py        下載模型前的第一步（Colab 的 run、本地版的 setup）：模型授權的重點、同意與紀錄
  mac/engine-patches/         Mac 版引擎（minimax-h3-mac）套用的補丁
  scripts/colab_login.py      兩段式登入（AI 給網址 → 你貼授權碼）
  remote/                     在 Colab 上跑：裝環境、下載模型、逐一生成
  workflows/                  直接送給 ComfyUI 的工作流：影片、圖片、配音（說明見裡面的 README.md）
  scripts/selftest_graph.py   不用 GPU 檢查每一種工作組出來的工作流
  references/                 manifest 格式、提示詞寫法、排錯
install/                      install.ps1（Windows）、install.sh（macOS／Linux）
tests/test_h3mac.py           Mac 版不用 GPU 的單元測試（python3 -m unittest discover -s tests）
INSTALL_FOR_AGENTS.md         給 AI 看的安裝步驟
localguide.md                 本地版（ComfyUI Desktop）說明
```

## 授權與來源

- 本 repo：MIT。
- 影片與圖片工作流的接法與參數來自 [minimax-h3-colab](https://github.com/dseditor/minimax-h3-colab)（同作者），已經整理成可以直接送 ComfyUI 的檔案。
- [google-colab-cli](https://pypi.org/project/google-colab-cli/)（Google，Apache-2.0）；登入流程照它的 `auth.py`。
- 模型依各自授權：MiniMax H3（[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)，**請先讀**，部分地區另有限制；授權的可接受使用政策要求公開發布生成的內容時清楚標明是 AI 生成，用 H3 開發的產品或服務另有 "Powered by MiniMax H3" 的鼓勵標示，商業產品另有條款）、P-Image-OSS（原名 P-H3-Image，PrunaAI；同上，它的文字編碼器以 [Qwen3-VL-4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 為基礎，那部分是 Apache-2.0）、Mac 快速路徑用的 pDMD 兩步 LoRA（[pdmd2026/pdmd_2NFE_lora](https://huggingface.co/pdmd2026/pdmd_2NFE_lora)）、Mac 版首尾格與參考生成用的 FL2V／Ref2V Turbo LoRA（[lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo)）、各 LoRA 見 [dseditor/minimax-h3-studio-assets](https://huggingface.co/dseditor/minimax-h3-studio-assets)。權重一律從來源下載、不放在這個 repo；每個模型儲存庫的用途、Hugging Face 授權標籤與授權檔列在 [NOTICE](NOTICE)。
- 前人經驗：[bockybocky/colab-gpu-runner](https://github.com/bockybocky/colab-gpu-runner)（MIT）的 Windows 補丁與排錯原則。
- H3 官方提示詞指南不轉載，skill 會請 AI 直接讀官方固定版本。

### 模型授權的義務

摘要，以 [MiniMax H3 Community License 英文全文](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)為準。這份授權只在它的 Applicable Territory（適用地區）內授予權利，
也就是全世界扣掉歐盟、英國、南韓和美國；在這些地區使用不在授權範圍內。執行這些權重或分享產出的人，同意下面幾點：

- **地區與產出（第 I.3、V.4 條）**：不得在適用地區以外使用、重製、修改、散布或展示 MiniMax H3 Works 或它們的產出。
- **商業產品標示「MiniMax H3」（第 IV.2 條）；年營收超過 2,000 萬美元（第 IV.1 條）**：使用 MiniMax H3 或 MiniMax H3 Works（含衍生模型）的商業產品或服務，介面上要顯著標示「MiniMax H3」。商業產品和服務的年營收超過 2,000 萬美元（或等值的其他貨幣）時，必須另外事先取得 MiniMax 的書面授權（聯絡 api@minimax.io）。
- **你讓誰使用（第 III.1、V.2 條）**：把 MiniMax H3 Works 或包含它們的產品、服務給別人用之前，要先用可執行、至少和第 V 條及 Exhibit A 一樣嚴格的條款約束每一位接收者或使用者，並告知這些限制適用。凡是收到 MiniMax H3 Works，或使用你的相關產品、服務的第三方，都必須給他們一份這份授權合約。
- **讓別人用它生成的產品或服務（第 V.5 條）**：提供給任何第三方的產品、服務或 Hosted Service，只要能用 MiniMax H3 或任何衍生模型生成產出，在開放之前和整個營運期間，必須實施、維持、測試並定期檢討合理且相稱的技術與組織防護措施，用來防止和減輕違反第 V 條或 Exhibit A 的存取、使用和產出；不得明知而停用、實質削弱這些措施或容許繞過；必須維持一個合理可及的管道讓人舉報疑似違規。收到善意舉報或實際得知違規時，必須盡快調查，並在能控制的範圍內採取合理步驟制止或減輕。
- **你交給別人的檔案（第 III.2、III.4 條）**：改過的檔案必須有顯著的聲明，說明你改過。散布給第三方時（透過 Hosted Services 的除外），必須附上「NOTICE」文字檔，內容是：「MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.」
- **不得改進其他模型（第 V.3 條）**：不得用 MiniMax H3 Works 或它們的產出改進其他 AI 模型（MiniMax H3 和它的衍生模型除外）。
- **AI 生成標示（可接受使用政策第 12 條）**：在任何公開場合分享的內容，必須清楚、顯著地標明是機器生成。
- **不得冒充他人（可接受使用政策第 13 條）**：沒有本人同意、授權或合法權利，不得冒充他人。聲音參考、配音和鎖音對嘴很容易踩到這條：只用你有權使用的臉和聲音。

DSLab 夢想空間實驗室 · 松音
