---
name: h3-multimodal-colab
description: Generate pictures, talking videos, video extensions and voice (TTS) with MiniMax H3 on the user's own Google Colab GPU, driven entirely from this computer through google-colab-cli. Use when the user asks to 生圖／改圖／生成影片／延伸影片／配音／TTS／讓角色說話／把分鏡生出來, or wants storyboard frames, clips or voice lines made with H3 — including when you yourself have no image or video tool. Runs on Google Colab (needs Google AI Pro; the user's computer needs no GPU) or, if the user prefers, on their own ComfyUI Desktop (local mode, scripts/h3local.py) or, on an Apple Silicon Mac with 24 GB+, locally with MLX (pictures: text-to-image and editing with up to 8 pictures; reference video from pictures, videos and audio, extensions, text-to-video, first/last-frame video, audio-locked lip-sync video and voice lines; scripts/h3mac.sh).
---

# H3 多模態生成（Colab GPU）

一顆 MiniMax H3 模型，在使用者自己的 Colab GPU 上生成：

| 種類 | 做什麼 | 底層 |
|---|---|---|
| `image` | 文生圖；或拿最多 8 張圖編輯（換表情、換衣服、換畫風、把人放進場景） | P-H3-Image（掛在同一顆 H3 上的 LoRA） |
| `video` | 參考生成（角色照／場景圖／聲音當參考）、頭尾格、純文字，2–15 秒，有聲音 | H3 Ref2VA／FL2VA |
| `video` + `extend` | 接著上一段影片往下演，成品自動接回原片 | Motion Context |
| `video` + `drive_audio` | **鎖音**：拿一段錄音（唱歌、念台詞）驅動畫面，嘴型跟著聲音走，成品的聲音就是原錄音 | T8 lock_source |
| `tts` | 配音：設計聲音，或拿一段聲音當音色參考說新台詞。開頭祭品、轉簡體、秒數都由程式處理（見 prompt-guide.md） | H3 32×32（只解碼聲音） |

你（大模型）負責**理解需求、寫提示詞、組工作清單、檢查成果**；生成全部在 Colab 上跑。
生成只需要 ComfyUI：腳本自動安裝、在背景啟動，把做好的工作流直接送給它，**使用者不需要另外安裝或打開任何網頁**。
所以就算你自己不能生圖，也能照這份 skill 把整套分鏡、影片、配音做完。

---

## 0. 第一次使用：先說花費，再問走哪一條路

**例外：Apple Silicon Mac 上已經裝好 Mac 版**（`uname -sm` 是 `Darwin arm64`，而且
`sh scripts/h3mac.sh check` 最後印出「✅ 可以開始生成」）：**不用問、不用講 Colab 花費**，生圖、改圖、參考生成、延伸、
純文字、頭尾格影片、鎖音、配音直接走下面「本地版（Apple Silicon Mac，MLX）」（這台裝好哪些，看 `sh scripts/h3mac.sh caps`）；只有使用者要求 Colab、或要做 Mac 版做不到的種類時，才回到這一節。

**先用一兩句話說清楚花費**（細節在下面「Colab 版」第 3 點）：Colab 要 Google AI Pro，L4 約每小時 1.5 點、
G4 約 11 點；每次開機先下載模型 3–5 分鐘，之後每段影片 L4 約數分鐘。

**說完花費，接著問這一題（這是唯一的分岔點，選了就去讀對應的檔案）**：
> 「這個技能**預設是一套客製化模型**（社群玩家調過的合併主模型＋加速 LoRA＋風格 LoRA，**著重表現力**：
> 動作、表情、運鏡比較有戲）。你也可以選：**官方模型**（只用 Comfy-Org 發布的完整 Ref2VA／FL2VA 權重，
> **著重參考力**：人物會比較像參考照，也適合公開專案、教學、機構），
> 或是**本地設定**（用你自己電腦的 ComfyUI Desktop，不花 Colab 點數）。要用哪一種？」

| 選擇 | 接下來讀 | manifest 要寫什麼 |
|---|---|---|
| **預設：客製化模型**（沒回答就是這個） | 本檔「Colab 版」一節 | 什麼都不用寫 |
| **官方模型** | `references/official.md`（換了哪些權重、哪些沒換、畫質差在哪） | 頂層加 `"model_set": "official"` |
| **本地設定** | https://github.com/dseditor/h3-colab-skill/blob/main/localguide.md ＋本檔「本地版」一節 | 同上，本地也可以選官方 |

- **Apple Silicon Mac（M 系列、24 GB 以上）**：使用者選「本地」、而這台是 Mac 時，不是 ComfyUI Desktop，
  而是 Mac 版 `scripts/h3mac.sh`（MLX，見下面「本地版（Apple Silicon Mac）」）。它做**生圖、改圖（最多 8 張）、參考生成（圖片、影片、聲音當參考）、
  延伸、純文字、頭尾格影片、鎖音（drive_audio）、配音（tts）**，和 Colab 版同一套類型；哪些類型這台裝好了，以 `h3mac.sh caps` 為準。
- 「官方」和「本地」可以疊：本地＋官方＝`h3local.py setup --official-only`，manifest 頂層寫 `official`。
- 本地要提醒：**ComfyUI Desktop 要先自己安裝好並打開**（https://comfy.org/download），而且需要 NVIDIA 顯示卡、
  16 GB 以上顯示卡記憶體、約 50 GB 硬碟。沒有就用 Colab。
- 選了就記住，之後每批照用。使用者中途說「改用官方／改回預設／改用本地／改回 Colab」就換。
- 兩組不是好壞之分，是**表現力與參考力的取捨**（見 official.md）。使用者沒有明確選，就用預設；
  但使用者說「人物要像」「不能走樣」「要公開使用」時，可以主動提官方組。

### 本地版（ComfyUI Desktop）
完整說明：https://github.com/dseditor/h3-colab-skill/blob/main/localguide.md 。和 Colab 版同一份 manifest、同一套提示詞規則，差別只有：
沒有 colab-cli、不用登入、不用等 GPU、沒有 15 分鐘保留與關機；影片預設 **480P**。
```
python scripts/h3local.py check            # ComfyUI 開了沒、缺哪些模型與節點
python scripts/h3local.py setup            # 第一次：下載缺的模型（約 50 GB）、節點組；先要同意模型授權（見下）
python scripts/h3local.py run h3job/manifest.json [--confirmed]
```
- 模型放 `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Shared\models`（例如 `C:\Users\<使用者>\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models`）；放別處加 `--models-dir`。
  這是 ComfyUI Desktop **所有安裝共用**的模型資料夾；`...\Comfy-Desktop\ComfyUI-Installs\<名稱>\ComfyUI\models` 只屬於其中一個安裝，有共用資料夾時不往那裡放（不然同一個模型會下載兩次）。
- `setup` 裝了新節點時，照它印出的指令裝節點套件，請使用者**重開 ComfyUI Desktop**，再 `check`。
- 可攜版 ComfyUI 回報不出自己的位置：加 `--comfy-dir <ComfyUI 資料夾>`。
- 延伸影片、參考影片要用到 **ffmpeg**：`check` 說找不到時，請使用者安裝（Windows：`winget install ffmpeg`）。
- **監看**：`run` 每 10 秒印進度，做好一個就放進 `out/`；你也可以直接看 `http://127.0.0.1:8188/queue`。
- 下面第 1 節的流程照走，只是第 6 步換成 `h3local.py run`，第 8 步不用問保留 GPU。

### 本地版（Apple Silicon Mac，MLX）
在 Mac（`uname -sm` 是 `Darwin arm64`）上，本地版一律用 `scripts/h3mac.sh`，**不要**用 h3local.py（它要 NVIDIA）。
完整說明在 localguide.md 的「Apple Silicon Mac 版」。同一份 manifest、同一套提示詞規則，差別：
```
sh scripts/h3mac.sh check                  # 引擎、模型、ffmpeg、可用記憶體與硬碟
sh scripts/h3mac.sh caps                   # 這台裝好的版本會做哪些類型（JSON：types 每種 ok／reason，job_fields 是這版認得的工作欄位；只看檔案，不到一秒）
sh scripts/h3mac.sh setup                  # 第一次：裝 uv／Python 3.12／引擎／ffmpeg，下載約 205 GB 模型（可以重跑）
sh scripts/h3mac.sh slim                   # setup 做完後可以騰出多少：約 63 GB 只有轉檔時才讀；使用者同意後加 --yes 才刪
sh scripts/h3mac.sh plan h3job/manifest.json [--profile …]   # 每段的規格與估計時間（JSON），不生成
sh scripts/h3mac.sh run h3job/manifest.json [--profile preview|quality] [--confirmed]
```
- **模型授權（Colab 和兩種本地版都一樣）**：第一次 `setup`（Colab 是第一次 `h3run.py run`）先印 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) 的重點。
  把下面幾點告訴使用者，**使用者說同意後**才加 `--accept-license` 重跑：
  - 只在適用地區內授予權利：全世界扣掉歐盟、英國、南韓、美國；不得在適用地區以外使用權重或產出（第 V.4 條）。
  - 公開分享的內容要清楚標明是機器生成（可接受使用政策第 12 條）。
  - 沒有本人同意、授權或合法權利，不得冒充他人（第 13 條）：聲音參考、配音、鎖音只用使用者有權使用的臉和聲音。
  - 商業產品標示「MiniMax H3」（第 IV.2 條）；年營收超過 2,000 萬美元（第 IV.1 條）：使用 MiniMax H3 或 MiniMax H3 Works（含衍生模型）的商業產品或服務，介面上要顯著標示「MiniMax H3」。商業產品和服務的年營收超過 2,000 萬美元（或等值的其他貨幣）時，必須另外事先取得 MiniMax 的書面授權（聯絡 api@minimax.io）。
  - 你讓誰使用（第 III.1、V.2 條）：把 MiniMax H3 Works 或包含它們的產品、服務給別人用之前，要先用可執行、至少和第 V 條及 Exhibit A 一樣嚴格的條款約束每一位接收者或使用者，並告知這些限制適用。凡是收到 MiniMax H3 Works，或使用你的相關產品、服務的第三方，都必須給他們一份這份授權合約。
  - 讓別人用它生成的產品或服務（第 V.5 條）：提供給任何第三方的產品、服務或 Hosted Service，只要能用 MiniMax H3 或任何衍生模型生成產出，在開放之前和整個營運期間，必須實施、維持、測試並定期檢討合理且相稱的技術與組織防護措施，用來防止和減輕違反第 V 條或 Exhibit A 的存取、使用和產出；不得明知而停用、實質削弱這些措施或容許繞過；必須維持一個合理可及的管道讓人舉報疑似違規。收到善意舉報或實際得知違規時，必須盡快調查，並在能控制的範圍內採取合理步驟制止或減輕。
  - 你交給別人的檔案（第 III.2、III.4 條）：改過的檔案必須有顯著的聲明，說明你改過。散布給第三方時（透過 Hosted Services 的除外），必須附上「NOTICE」文字檔，內容是：「MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.」
  - 不得改進其他模型（第 V.3 條）：不得用 MiniMax H3 Works 或它們的產出改進其他 AI 模型（MiniMax H3 和它的衍生模型除外）。

  全新安裝、沒有終端機時不加就停在 exit code 65，模型、引擎都還沒下載（沒有 `uv` 時會先裝它）。服務或 CI 代已同意的使用者跑
  setup 時設 `H3MAC_ACCEPT_LICENSE=1`。已經有權重的舊安裝不會被擋：印一次重點，記為 existing-install。同意紀錄在
  `~/.config/minimax-h3-mlx/license-accepted.json`（和引擎共用），之後不再問。旗標和環境變數都不能自己加。
- **使用者想自己點、或要用手機看**：`sh scripts/h3mac.sh ui`（http://127.0.0.1:7865/；`--lan` 給使用者自己的手機，終端機印 QR code）。
  七種工作的表單、進度、取消、紀錄與重跑；第一次會先問授權、用到人聲會先問同意。介面和你的 `run` 共用 run.lock：你的批次在跑時，介面的工作會等。
  說明在 repo 的 `docs/ui.md`。
- **要用工具呼叫而不是跑指令**：`sh scripts/h3mac.sh mcp` 是 stdio MCP 伺服器（caps／check／plan／run／status／cancel／results，和介面同一個佇列與紀錄）。
  Claude Code：`claude mcp add --transport stdio --scope user h3mac -- sh <skill 完整路徑>/scripts/h3mac.sh mcp`；
  Codex：`codex mcp add h3mac -- sh <skill 完整路徑>/scripts/h3mac.sh mcp`（`tool_timeout_sec` 設 120 以上）。
  `run` 的 `accept_license`、`voice_consent`、`confirmed` 只在使用者看過、同意後才帶 true。說明在 repo 的 `docs/mcp.md`。
- **換社群模型**（使用者指名 Singularity V3 或別的 H3 社群模型時才做，平常用官方模型）：`sh scripts/h3mac.sh setup --model v3` 會從作者的頁面下載約 136 GB、在這台轉好約 64 GB，
  先告訴使用者這兩個數字。做好後在 manifest 最外層或工作裡寫 `"model": "v3"`，影片、配音和圖片都用它（圖片只在 M5 Ultra 256 GB 上量過，24 GB 的 Mac 沒試過，先跟使用者說）；裝了哪些、齊不齊看 `caps` 的 `models`。那一組不齊時工作會 skipped，不會改用官方模型。
  和 `model_set` 不同（那是 Colab／ComfyUI 的欄位）。和官方模型差在哪、什麼還沒測過：localguide.md 的「社群模型組」。
- 一定從 `h3mac.sh` 進去：沒有 Xcode 命令列工具的 Mac，`python3`／`git` 一碰就跳安裝視窗。
- 480P、5 秒一段 2–8 分鐘；`quality`、720P、10 秒以上、有參考影片的更久（`run` 會先印估計，長的超過 40 分鐘），比工具的前景逾時長：**在背景跑、輸出寫進 log，再用短指令看進度**：
  ```
  nohup sh scripts/h3mac.sh run h3job/manifest.json > h3job/run.log 2>&1 &
  tail -3 h3job/run.log          # 每 10 秒一行進度，做完最後一行是「完成：…」
  cat h3job/out/results.json     # 每段的 status、file、seed、warning／reason
  ```
  還在跑時不要再送一批（會被鎖擋下）。要中止就 `pkill -f h3mac.py`：它會停掉引擎，在 results.json 記下中斷。
- **生成 `type: "image"`（生圖、改圖）、`type: "tts"`（配音），和 `type: "video"` 的 `ref`（預設）、`text`、`frames`、`extend`、`drive_audio`（鎖音）**。
  送出前跟使用者說一句會花多久（下面每一種都有 24 GB 的實測時間）；配音的聲音和 Colab 版不會一模一樣（這裡是官方 Ref2VA，Colab 是社群合併模型）；鎖音的聲音就是原錄音。
  - `image`（P-Image-OSS：H3 的 DiT 加 PrunaAI 的 LoRA，平常是官方的 DiT，寫 `"model": "v3"` 就是 V3 的；Qwen3-VL-4B 文字編碼器、它自己的圖片 VAE）：和 Colab 版同一套規劃。
    `size` 是長邊：`1K`／`1.3K`／`1.6K`／`2K`（預設）／`2.7K`；`aspect` 寫 `auto` 就照第 1 張圖（沒有圖就是正方形）。
    `inputs` 最多 8 張圖，**第 1 張是要被改的那張**，其餘是參考，提示詞用 `@圖片N` 點名；沒點名的圖、不是圖片的素材不會用到（有 warning）。
    固定 8 次 DiT、沒有 CFG。`inputs` 和 `frames` 的 `first`／`last` 都可以寫同一批前面 image job 的 `@id`
    （例如先生一張角色圖，再拿來改、或當影片首格）：會等那一張做好再規劃；它失敗或被跳過，這一段也 skipped。
    24 GB Mac 實測：1K 約 25–30 秒、2K 約 80 秒（記憶體峰值 8–12.5 GB；1,600 列以下的圖留 10 GB 區塊在記憶體），更大的圖和改圖以 `run` 的估計為準；連續的幾張圖（最多 8 張）用同一個引擎跑，4 張 1K（含一張改圖）約 2.6 分鐘，分開跑約 3.6 分鐘；
    參考圖越多越慢（1K 放 8 張約 10 分鐘），`run` 會照實測印估計。第 2 張以後的參考圖用 1 MP 進 VAE（第 1 張用畫面大小）。
    記憶體 96 GB 以上的 Mac 讓整顆 DiT 常駐：2K 約 17 秒、2K 改一張圖約 47 秒。超過列數上限的會 skipped，reason 寫列數和怎麼改小。
  - `ref`（Ref2VA）：`inputs` 放圖片（人物、服裝、場景）、影片（動作、場景、運鏡）和聲音檔（音色、音樂），
    提示詞用 `@圖片N`／`@影片N`／`@音訊N` 點名；沒點名的素材不會用到（results.json 會有 warning）。
    至少要一張圖或一支影片，聲音不能單獨當參考。手機直拍照（EXIF 轉向）、直拍影片（旋轉標記）會先轉正。
    參考圖照 ComfyUI 的預設縮到和畫面一樣的面積（`match`）。480P、5 秒 preview 一張圖約 4.5 分鐘、九張約 8 分鐘（M6、24 GB 實測，記憶體峰值 10.6／8.7 GB；setup 第 ⑧ 步轉好 Ref2VA 的 W8A8）。
    沒有台詞的片段，`overall_soundscape` 寫至少一種具體的聲音（風聲、腳步聲、杯子放下）：只寫安靜或不寫，16:9 的片段會自己冒出像說話的聲音，寫「沒有人說話」也沒有用（試過一張圖、兩個種子）。
    參考影片只取和這一段一樣長的開頭，也縮到畫面的面積（ComfyUI 是放到 768 短邊，這台跑不動）。
    它有聲音時，聲音自動當成參考、排在聲音檔前面：`@音訊N`／`<Audio N>` 永遠是 inputs 裡第 N 個聲音檔
    （送給 H3 前自動改號），影片自己的聲音不用、也不能點名。
    **參考影片很貴**：一支 5 秒的參考影片讓這一段變成約 14 分鐘、峰值約 14.5 GB（24 GB 的 M6 實測），
    3 秒的約 9 分鐘（估計）。M5 Ultra 實測：5 秒的參考影片 3.6 分鐘、峰值 36 GB；兩支 5 秒的約 7.5–8 分鐘、峰值 38 GB（人物照第一支、場景和動物照第二支）。
    太長的直接 skipped，reason 寫估計的分鐘數：超過 4 萬列（例如兩支 5 秒的參考影片）；128 GB 以上的 Mac 是 10 萬列。鎖音片段有參考影片時也一樣。
  - `extend`：寫前面某個 job 的 id（同一批，會等它做好再規劃）或一支影片檔。原片的最後 22 格和最後 1 秒的聲音釘在新片開頭。
    想要更清楚、更快，可以加 `"extend_from": "latent"`：原片是這裡做的、尺寸相同、沒有再剪過，就從它留下的原始畫面資料
    （`.h3mac/tails/`）接著拍；23 次有 3 次接點會跳一下，自動檢查抓到 2 次，所以拍完一定要看接點。
    results.json 的 `continued_from` 寫這次用哪一種（`latent`／`pixels`）。兩種都會把原片最後一格加成
    最後一張參考圖，生成後切掉開頭、接回原片：`out/<id>.mp4` 是接好的完整版，`out/<id>_part.mp4` 是新的那一段。
    `seconds` 是新生成的長度（含被切掉的 0.92 秒），所以新的部分比 seconds 短將近一秒。480P、5 秒 preview 約 6 分鐘（24 GB 的 M6 實測；M5 Ultra 1.5 分鐘，720P 4.5 分鐘）。
  - `frames`：`first`／`last` 放首格、尾格圖片（manifest 旁邊的檔案），或同一批前面 image job 的 `@id`。
    首格是前一支片子的最後一格時，加 `"from_clip": true`：每接一次畫面會軟一點，這樣會多補一些細節（只在沒有尾格、5.5 秒以內的 `preview` 有作用）。
    `aspect` 寫 `auto` 就照首格的比例。results.json 會多 `first_frame_match`／`last_frame_match`
    （第一格／最後一格和圖片的 PSNR、SSIM），低於 20 dB 會有 warning：看一下第一格。480P、只有首格的 preview（M6、24 GB，記憶體峰值 11.2 GB）：5 秒約 2.6 分鐘（有人說話約 2.9 分鐘）、10 秒約 9 分鐘；720P 5 秒約 8.6 分鐘（推算）；有尾格的走四步，會再久一些。
  - `drive_audio`（鎖音）：和 Colab 同樣的規則（`ref` 或 `text` 模式、不能 `frames`／`extend`、inputs 不放聲音、
    一段 ≤ 15 秒、長度＝錄音長度），提示詞的 `@音訊1` 就是這段錄音。錄音直接鎖進影片的聲音（不重新生成），
    畫面跟著它對嘴；成品的聲音就是原錄音（照它自己的取樣率，剪或補到影片長度），results.json 寫
    `"audio_source": "recording"`。一次全尺寸生成（Colab 是先小後放大兩段）。480P、5 秒 preview 約 4.6 分鐘（24 GB 實測 277 秒，峰值約 10.5 GB；setup 第 ⑧ 步的 Ref2VA W8A8 沒有轉好時約 7 分鐘）；128 GB 以上的 Mac 會把 DiT 留在記憶體裡，約 1–1.5 分鐘。更長的段落在 24 GB 上（估計，沒有實測；有一張參考圖）：480P preview 10 秒約 13 分鐘、15 秒約 25 分鐘，720P 5／10／15 秒約 18／46／80 分鐘，quality 再約 ×1.9；以 `run` 印出的估計為準，送出前先跟使用者說。
  - `tts`（配音）：和 Colab 同一套提示詞處理（開頭祭品「嗯。」、繁轉簡、秒數），32×32 只解聲音，`voices` 最多 3 條
    （檔案或 `@id`，例如前一句配音的成品），成品是 `out/<id>.wav`，已經切掉開頭的「嗯」（results.json 的
    `lead_cut`）。配音用 setup 轉好的 4-bit Ref2VA：一句 5 秒約 25 秒、15 秒約 40 秒（24 GB，峰值約 12.7 GB），沒轉的話用 BF16 約 50 秒；同一句 4-bit 和 BF16 的辨識錯字率一樣。
  哪些類型這台裝好了，以 `h3mac.sh caps` 為準；沒裝好的那種會寫成 `"status": "skipped"`、`"unsupported": true` 和原因。
- `--profile preview`（預設，試拍）／`quality`（定稿）：`quality` 是 8 次 DiT，`preview` 依片段自己選做法（`run` 會印出來，不用你選）：
  - **純文字，480P／720P、5～10 秒**（任何比例；720P 沒有 21:9）：快速路徑。先用 Turbo v4 做完聲音，再用 pDMD 兩步把畫面畫在全尺寸上，臉乾淨。畫面構圖偏近景。15 秒不走（臉上會有深色筆畫）。
  - **只有首格圖片，5.5 秒以內**：用專為首尾圖做的 LoRA 走三步，比四步快；更長的、有尾格的走四步。第一步都在三分之二大的畫布上畫，再放大畫完（results.json 的 `first_canvas`、`first_canvas_forwards`）。
  - **其他**（參考素材、延伸、鎖音、超過 10 秒）：四步，都在全尺寸。
  - **有人說話的片段，純文字（5～5.5 秒）和只有首格的（5.5 秒以內）**：先照整段提示詞做聲音，再把說出口的話從畫面的提示詞拿掉，台詞才不會燒成字幕。說出口的話用 `<d>[語言] …</d>` 寫最準；提示詞要求字幕時不拿掉。results.json 的 `picture_prompt` 是畫面實際用的提示詞。
  - 使用者只想快點看構圖時，480P、16:9 或 9:16、5 秒的純文字可以加 `"quick": true`：約 1.5 分鐘，但臉上可能有小黑點，聲音底下有轟聲，台詞可能燒成字幕。有人物的成品不要用。
  - 純文字要指定步數時，在工作裡寫 `"steps"`：2、4 或 8（和 `fast`、`quick`、`quality` 矛盾時會跳過並寫明原因）。四步比兩步慢（M5 Ultra 480P 5 秒約多 15 秒，24 GB 的 M6 估計多約 1.5 分鐘），也不會把台詞從畫面的提示詞拿掉：有人說話時，做好要看有沒有字幕。
  - **成群的小亮點**（螢火蟲、燈串）可能變成規則的點狀紋路：官方模型和 `v3`、兩步和四步、480P 和 720P 都出現過，多走幾步或改 720P 不保證避開。交件前先看這種畫面，有紋路就換一個 `seed` 重做，可能有用；試過哪些片段：localguide.md 的「已知限制」。
  - 24 GB 的 M6：純文字 480P 5 秒約 2.3 分鐘、10 秒約 6 分鐘、720P 5 秒約 7 分鐘（實測）；720P 10 秒約 25 分鐘（只量過一次，當時還有別的工作在跑），記憶體峰值 18.9 GB，先關掉其他吃記憶體的程式。480P、5 秒的 quality 約 7 分鐘（實測，峰值 9.3 GB）。
  - 這些做法都是有損的，和四步的成片不同：LoRA 不同，W8A8 的 DiT 和 int8 影片解碼也不是逐位相同。同一個 seed 換 quality 會是另一支更細的影片，不是放大。
  - 缺權重時（`setup` 第 ⑤、⑥ 步準備）自動用四步，`check` 會說缺什麼。要自己關掉：`H3MAC_FAST_PATH=0` 全部關（preview／quality 實測 8.0／13.8 分鐘），`H3MAC_PICTURE_TURBO=0` 首尾格都走四步，`H3MAC_SMALL_START=0` 每一步都用全尺寸。
- 估計時間照實測算：24 GB 的 M6、256 GB 的 M5 Ultra。其他晶片照 M6 算，摘要會註明「沒有量過」（`plan` 的 `estimate_measured` 是 false）：先跟使用者說可能差很多。
- 兩支以上一定先給使用者看 `run` 印出的規格與估計時間，再 `--confirmed`；超過 10 秒的段落、參考素材和鎖音要久得多，以 `run` 印出的估計為準。
- 第 1 節的流程照走：第 6 步換成 `h3mac.sh run`，第 8 步不用問保留 GPU；
  第 7 步看 `out/results.json` 每段的 `warning`（例如 intensity 沒有作用、實際秒數）並告訴使用者。

### Colab 版：先跟使用者說清楚，再安裝

如果 `python scripts/h3run.py check` 找不到 colab 或還沒登入，**先停下來**，用使用者的語言說明這六件事，等對方說「好」才開始：

1. **會做什麼**：在使用者的 Google 帳號開一台 Colab GPU，裝 ComfyUI＋H3，生成完把檔案下載回這台電腦，然後**關掉那台 GPU**。
2. **要什麼訂閱**：至少 **Google AI Pro**（附 Colab 運算單元）。Plus 不夠。在 Colab 右上角「資源」可以看剩多少點。
3. **花多少點**：L4 約每小時 1.5 點（≈ RTX 4060，練習用），G4 約每小時 11 點（≈ RTX Pro 6000，快）。每次開機要先裝環境＋下載約 50 GB 模型（加生圖約 60 GB），Colab 網路快，大約 3–5 分鐘；之後每段影片 L4 約數分鐘。
4. **會從哪裡抓什麼**：GitHub 的 ComfyUI、3 個節點組；Hugging Face 的 H3 模型（Comfy-Org、OliviaRossi PRISM、PrunaAI P-H3-Image、dseditor 鏡像的 LoRA）。**全部下載到 Colab 上，不佔這台電腦的空間。**
5. **何時要登入**：只有第一次。你會給他一個 Google 網址，他用**有 AI Pro 的帳號**登入、按允許，把頁面上的授權碼貼回對話。token 存在 `~/.config/colab-cli/token.json`，之後不用再登入。
6. **模型授權**：把上面「模型授權（Colab 和兩種本地版都一樣）」那幾點告訴他。他同意後，第一次 `h3run.py run` 加 `--accept-license`；沒有紀錄也沒加時停在 exit code 65，不會開 GPU、什麼都不下載。同意過一次就不用再加。

說明完、使用者同意安裝後，再問兩個選擇（**沒有回答就用預設**），記住他的答案，之後每批照用：
- **要不要安裝生圖？**（預設：**不裝**。使用者已經有別的生圖工具時就不需要；裝的話每次開機多下載約 10 GB）
  要的話，之後的 `h3run.py run` 都加 `--with-pictures`。沒裝的時候，批次裡有圖片工作仍會自動下載，但先問過使用者。
- **要用更快的 G4 嗎？**（預設：**L4**。G4 約每小時 11 點，L4 約 1.5 點）
  選 G4 時要告訴使用者：**影片預設會是 720P**（L4 預設 480P）。

安裝：照 repo 的 `INSTALL_FOR_AGENTS.md`（裝 uv → google-colab-cli 0.7.4 → Windows 補丁 → 放好這個 skill）。
登入：
```
python scripts/colab_login.py url          # 把網址給使用者
python scripts/colab_login.py code <授權碼>  # 使用者貼回來之後
python scripts/h3run.py check              # 看到剩餘運算單元＝成功
```

---

## 1. 每次生成的流程

1. **問清楚要什麼**（或從使用者給的分鏡、劇本裡讀出來）：幾張圖、幾段影片、哪些台詞、誰的臉、什麼比例。
   **只做使用者要的**：要一支影片就只送一支，不用湊齊圖片／影片／配音，也不用照 `manifest.md` 示範的數量。
2. **準備輸入檔**：角色照、場景圖、參考聲音放進一個工作資料夾，例如 `h3job/inputs/`。
3. **寫提示詞**：照 `references/prompt-guide.md`。影片一定要寫完整的英文六段式（短提示詞會讓 H3 在畫面上燒字幕）。
4. **寫 `manifest.json`**：格式見 `references/manifest.md`。整批一次送，不要一個一個開機。
5. **確認規格與花費**：
   - **兩支以上的影片，一定要先跟使用者確認規格**：解析度（480P／720P）、直式或橫式（9:16／16:9）、每段秒數。
     長任務生成時間很長，規格錯了要整批重來。`h3run.py` 在兩支以上影片時**沒有 `--confirmed` 不會開機**，
     它會先印出這批的摘要（數量、總秒數、解析度、比例、L4 的時間估計），把那段摘要給使用者看，確認後再加 `--confirmed`。
   - 沒指定解析度時：L4 用 480P、G4 用 720P。
   - 第一次的批次先用 L4、480P、5 秒試一段。
6. **送出**：
   ```
   python scripts/h3run.py run h3job/manifest.json --gpu L4
   ```
   （第一次、使用者同意模型授權之後，多加 `--accept-license`）
   它會開機 → 上傳 → 背景生成 → 每 30 秒回報 → 每完成一個就下載到 `h3job/out/`。
7. **檢查成果**：圖片打開看；影片至少抽幾格看＋聽聲音；有錯就只重做那一個（改 prompt 或 seed）。
8. **回報，並問使用者要不要保留 GPU**：每個檔案的路徑、花了多久、用了哪個 seed；有失敗的說原因。
   做完之後 GPU **先留著 15 分鐘**（模型都還在上面）。一定要問一句：
   「要繼續生成或修改嗎？要的話 GPU 先留著（L4 一小時約 1.5 點）；不用的話我現在關掉。」
   - 要繼續 → 下一批加 `--session <名字>`，不用重新下載模型（省 3–5 分鐘）
   - 要多留一下 → `python scripts/h3run.py keep --session <名字> --minutes 60`（最多 240）
   - 不用了 → `python scripts/h3run.py stop --session <名字>`
   - **使用者沒回答也沒關係**：本機有一個獨立的計時器，15 分鐘沒有新工作就自動關掉，對話結束了也照樣會關。

### 要延伸或補拍時
- 使用者常常看完影片才說「接著往下演」「這段重做」。GPU 還留著的時候，下一批加 `--session <名字>` 沿用，模型不用重新下載。
- 確定只做一次（例如使用者說「做完就關」）：第 6 步加 `--stop-after`。
- 中途失敗、被中斷的批次**一律馬上關機**，不會留著。
- `python scripts/h3run.py sessions` 會列出開著的 GPU 和各自還剩幾分鐘自動關閉。

---

## 2. 任務判準（你要替使用者決定的開關）

### 影片模式
| 情況 | 用 |
|---|---|
| 有角色要說話、對戲、要鎖住臉和衣服 | `mode: "ref"`，角色照＋場景圖放 `inputs`，提示詞用 `@圖片N` 點名 |
| 動作必須落在某個姿勢、換場要精準銜接 | `mode: "frames"`，`first`／`last` 放首格、尾格 |
| 空景、氣氛、快速試想法 | `mode: "text"` |
| 「接著往下演」「再長一點」 | `mode: "ref"` ＋ `extend: "<上一段的 id 或影片檔>"`；提示詞從上一段最後一格的樣子寫起 |
| 已經有歌／錄音，要角色對嘴唱或講 | `drive_audio: "<錄音檔>"`，用 `ref`（有角色照）或 `text` 模式，**不能用 `frames`**（要從一張圖開始，就把它放進 `inputs` 用 ref）；提示詞用 `@音訊1`（＝這段錄音）寫「她跟著 @音訊1 唱」，並照錄音內容寫出歌詞與時間 |

鎖音的規則：一段錄音 ≤ 15 秒，**長度就是影片長度**（不用填 `seconds`）；長歌先切在樂句之間，每段一個 job。
`inputs` 裡不要再放聲音檔，也不能和 `extend` 一起用。聲音不會被重新生成，所以歌詞、旋律都不會跑掉。

對話和衝突場面**用 ref 最穩**：首格會把還沒進場的人也畫進畫面，參考生成不會。

### 動作強度 `intensity`（預設 `off`）
| 內容 | intensity |
|---|---|
| 對話、文戲、情緒、靜態、產品、風景 | `off`（**平常一律關**：動作 LoRA 會讓人亂動、表情變誇張） |
| 走路、跳舞、轉身、日常移動 | `low` |
| 追逐、跑酷、摔倒、明顯肢體動作 | `mid` |
| 武打、格鬥、怪物戰、爆炸、連續攻防 | `high` |

`intensity` 不是 off 時，會掛上戰鬥、動作修復、速度三顆 LoRA（強度 × 0.6／1.0／1.3）。

### 解析度與長度
- 試拍：`480P`、5 秒。定稿：`720P`。直式短片 `9:16`。
- 一段 2–15 秒；更長就切成多段，或用 `extend` 接。
- 台詞字數 ≈ 秒數 × 4（中文）。超過會講太快或吃字；動作戲可以沒有台詞。

### 圖片
- `size`: `2K` 為預設（P-H3 在 2K 以上最好），要快就 `1.6K`。
- 編輯：`inputs` 第 1 張是**要被改的那張**，其餘是參考，最多 8 張。
- 長段文字畫不好：海報、信件、手機訊息只放短字，引號包起來。

### TTS
- 純配音、旁白、角色台詞、廣播劇。一段 ≤ 15 秒、最多 3 個說話的人。
- 要固定某人的聲音：把他的聲音檔放 `voices`（≤ 3 條，對應 `<Audio 1..3>`）。
- 沒有參考聲音就照描述設計，描述**一定要寫性別和年齡**（「A seven-year-old boy」「An adult woman」）。

---

## 3. 失敗時

先看 `references/troubleshooting.md`。最常見：
- `沒有登入`／token 過期 → 重跑 `colab_login.py url`。
- 點數不足、分配不到 GPU → 換 L4 或晚點再試；**不要**改成 A100（很貴）。
- 某一段生成失敗 → 讀 `out/results.json` 的 error，只重送那一段（可以 `--session` 沿用還開著的機器）。
- 中途斷線 → 先 `h3run.py sessions`，有殘留就 `stop`，再重送。
