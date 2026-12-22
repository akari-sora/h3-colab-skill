# 本地版：用自己的顯示卡跑（ComfyUI Desktop）

同一個 skill、同一份 `manifest.json`，改成在**你自己的電腦**上生成：
AI 一樣負責寫提示詞、組工作清單、檢查成果；生成交給你電腦上的 ComfyUI Desktop（`127.0.0.1:8188`）。

和 Colab 版的差別只有**模型與節點裝在哪裡**：

| | Colab 版（`h3run.py`） | 本地版（`h3local.py`） |
|---|---|---|
| GPU | 租 Colab 的 L4／G4，扣運算單元 | 你自己的顯示卡，不扣點 |
| 要裝什麼 | colab-cli、登入一次 | **ComfyUI Desktop**（自己先裝好）＋模型＋3 個節點組 |
| 模型 | 每次開機下載到 Colab（3–5 分鐘） | **只下載一次**，放在 `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Shared\models` |
| 等 GPU | 尖峰時段可能分配不到 | 不用等 |
| 做完 | GPU 留 15 分鐘，再自動關機 | 沒有這件事，ComfyUI 開著就能一直做 |
| 影片預設 | L4 480P／G4 720P | **480P** |

## 需要什麼

- **ComfyUI Desktop**：https://comfy.org/download 。**請先自己安裝好、打開一次**（AI 不會替你裝這個）。
- **顯示卡**：NVIDIA，**16 GB 以上**的顯示卡記憶體（24–32 GB 比較從容）。不到 16 GB 請用 Colab 版。
- **硬碟**：約 **50 GB**（加生圖再約 10 GB）。
- **Git**：用來下載節點組。
- **ffmpeg**：延伸影片、參考影片要用（Windows：`winget install ffmpeg`）。沒有它圖片、純文字影片、配音照樣能做。

## 給 AI 的一句話

已經裝好 skill 的話，直接說：

```text
我想改用自己電腦上的 ComfyUI Desktop 來生成（不用 Colab）。請照 h3-multimodal-colab 的 localguide.md 幫我檢查缺什麼、裝好模型與節點，之後的生成都在本地跑並幫我監看。
```

還沒裝 skill 的話，先照 [README](README.md) 的一行安裝（本地版用不到 Colab 登入，安裝時跟 AI 說「我只用本地版」就好）。

## AI 會做的事（指令）

```
python <skill>/scripts/h3local.py check            # ComfyUI 有沒有開、缺哪些模型與節點
python <skill>/scripts/h3local.py setup            # 同意模型授權後，下載缺的模型、節點組（只有第一次）
python <skill>/scripts/h3local.py run h3job/manifest.json   # 生成，檔案放進 h3job/out/
```

1. **check**：連 `127.0.0.1:8188`，回報 ComfyUI 版本、顯示卡、缺的模型與節點。ComfyUI 沒開會叫你先打開。
2. **setup**：
   - 先印模型授權 MiniMax H3 Community License 的重點（適用地區是全世界扣掉歐盟、英國、南韓、美國；第 V.4 條管產出；
     公開分享要標明是機器生成；不得冒充他人；其餘見 [README 的義務摘要](README.md#模型授權的義務)），你輸入 `accept` 才往下。
     AI 代你操作、沒有終端機時，它會先把重點告訴你，你同意後才加 `--accept-license`。同意過的授權 sha256 記在 `~/.config/minimax-h3-mlx/license-accepted.json`，之後不再問。
     已經下載過模型的舊安裝不會被擋：只印一次重點，記為 existing-install。服務或 CI 用 `H3MAC_ACCEPT_LICENSE=1`。
   - 模型下載到 `%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Shared\models\<資料夾>`
     （例如 `C:\Users\<你>\AppData\Local\Comfy-Desktop\ComfyUI-Shared\models`；你放在別處就加 `--models-dir <路徑>`）。
     舊版 Desktop 的共用資料夾在 `C:\Users\<你>\ComfyUI-Shared\models`，找不到新位置時會自動改用它；兩個都沒有才會用該安裝自己的 `models`。
     這是 ComfyUI Desktop **所有安裝共用**的模型資料夾；`...\Comfy-Desktop\ComfyUI-Installs\<名稱>\ComfyUI\models`
     只屬於其中一個安裝，有共用資料夾時不會往那裡放（不然同一個模型會下載兩次）；沒有共用資料夾時才用 ComfyUI 自己的 `models`。已經有的不會重抓——判斷方式是**直接問 ComfyUI 它看得到哪些檔案**，
     放在任何 ComfyUI 認得的資料夾都算。
   - 節點組：ComfyUI 已經認得全部節點就**跳過**（避免同一組節點裝兩次）；缺的才裝到 ComfyUI 的 `custom_nodes`，
     接著它會印出一行「用 ComfyUI 自己的 Python 安裝節點套件」的指令，跑完**重新啟動 ComfyUI Desktop**，再 `check` 一次。
3. **run**：和 Colab 版同一份 manifest。兩支以上影片一樣要先跟你確認規格（`--confirmed`）。
   每 10 秒回報一次進度，做好一個就放進 `out/`，最後寫 `out/results.json`。

## 要下載的東西

模型（約 50 GB）：

| 資料夾 | 檔案 | 來源 |
|---|---|---|
| `diffusion_models` | `Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors` | OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM |
| `text_encoders` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | Comfy-Org/MiniMax-H3 |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors`、`minimax_h3_audio_vae_fp32.safetensors` | Comfy-Org/MiniMax-H3 |
| `loras` | `pika_h3_flex_ref2va_v1_bf16.safetensors` | Comfy-Org/MiniMax-H3 |
| `loras` | turbo／MysticXXX／H3_Combat_V2／Motion_Repair／H3_SPEED_slider | dseditor/minimax-h3-studio-assets |
| `semantic_bridge/t8_compat` | `BUNNY_H3_ActionLogic_Bridge_V1_T8_Compat.safetensors` | dseditor/minimax-h3-studio-assets |
| `latent_upscale_models` | `minimax_h3_latent_upscaler_3d_fp16_V2.safetensors` | dseditor/minimax-h3-studio-assets |

生圖（選用，`setup --with-pictures`，約 10 GB）：PrunaAI/P-H3-Image-Comfy 的 LoRA、文字編碼器、圖片 VAE。

節點組（3 個）：[minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)、
[comfyui-SelfLift](https://github.com/facok/comfyui-SelfLift)、
[ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context)。
圖片生成要較新的 ComfyUI（有 `PH3ImageConditioning` 節點）：`check` 說缺它時，先把 ComfyUI Desktop 更新到最新版。

完整清單以 `remote/remote_job.py` 的 `BASE_MODELS`／`PICTURE_MODELS`／`NODES` 為準（本地版與 Colab 版共用同一份）。

## 排錯

| 症狀 | 處理 |
|---|---|
| `127.0.0.1:8188 沒有回應` | 打開 ComfyUI Desktop，等它完全載入再試 |
| `找不到 ComfyUI 的資料夾` | 可攜版 ComfyUI 不會回報自己的位置：加 `--comfy-dir <有 input、custom_nodes 的那一層>` |
| `ComfyUI 不認得這些節點` | 節點組沒裝好、或裝了還沒重開 ComfyUI；`PH3ImageConditioning` 缺＝ComfyUI 太舊 |
| 顯示卡記憶體不足 | 降到 480P、縮短秒數；關掉其他吃顯示卡的程式；還是不行就用 Colab 版 |
| `找不到 ffmpeg` | 延伸影片、參考影片需要它：`winget install ffmpeg`，裝好重開終端機 |
| 某一段失敗 | 看 `out/results.json` 那一段的 `error`，只重送那一段（做好的會自動跳過） |

完整的執行紀錄在 manifest 旁邊的 `.h3local/runner.log`。只需要 ComfyUI：工作流直接送給 `127.0.0.1:8188`，不會另外開別的程式或網頁。

## 實測（2026-11-05，RTX 5090）

| 工作 | 時間 |
|---|---|
| 配音 6 秒 | 14 秒 |
| 影片 3 秒、480P、9:16、純文字 | 25 秒 |

---

<a id="mac-mlx"></a>

# Apple Silicon Mac 版：用 MLX 在 Mac 上跑（`h3mac.py`）

沒有 NVIDIA 顯示卡、但有 **M 系列晶片、24 GB 以上統一記憶體**的 Mac，用這一版：
同一份 `manifest.json`、同一套提示詞規則，生成交給 Mac 上的 MLX 引擎
[minimax-h3-mac 的 mac-m6 分支](https://github.com/akari-sora/minimax-h3-mac/tree/mac-m6)（基於 [Argus-AiTeam 的 MLX 引擎](https://github.com/Argus-AiTeam/minimax-h3-mac)，Apache-2.0），不用 ComfyUI、不用 Colab。

| | 本地版（`h3local.py`） | Mac 版（`h3mac.py`） |
|---|---|---|
| 硬體 | NVIDIA 16 GB+ | Apple Silicon，24 GB+ 統一記憶體 |
| 要裝什麼 | ComfyUI Desktop＋節點組 | 什麼都不用先裝：`setup` 自己裝 uv、Python 3.12、引擎、ffmpeg |
| 模型 | 約 50 GB | 約 200 GB 下載（含生圖約 15 GB）＋約 14 GB 自己轉的 4-bit 文字編碼器、2 GB 轉好的 Ref2V Turbo、1.4 GB 轉好的 P-Image LoRA、25 GB 轉好的配音用 4-bit Ref2VA、兩份各約 19 GB 的 W8A8 區塊（FL2VA、Ref2VA），全部在 `~/h3` |
| 能做什麼 | 全部 | **生圖與改圖（`image`，最多 8 張）、參考生成（圖片、影片、聲音，`mode: "ref"`）、延伸（`extend`）、純文字（`text`）、頭尾格（`frames`）、鎖音（`drive_audio`）、配音（`tts`）** |
| 影片預設 | 480P | 480P（和 Colab／本地版一樣的畫面大小） |

純文字與頭尾格用 MiniMax 官方 FL2VA 權重：Argus 校準的 INT8 DiT（約 38 GB）、本機轉的 4-bit 文字編碼器、
原生 MLX 的 Turbo v4 LoRA。參考生成與延伸用 MiniMax 官方的 Ref2VA DiT（BF16 原檔，66 GB，不轉檔直接串流）
和 Comfy-Org 的 Ref2V Turbo 4 步 LoRA（`setup` 轉成引擎的格式）；文字編碼器、VAE 兩邊是同一份檔案。
DiT 一個區塊一個區塊從 SSD 串流進來，所以 38／66 GB 的模型在 24 GB 的 Mac 上跑得動。

## 指令

Mac 沒有裝 Xcode 命令列工具時，`python3` 和 `git` 都不能用，所以一律從 `h3mac.sh` 進去
（它會先裝固定版本、核對過 sha256 的 uv，再用 uv 的 Python 3.12 跑 `h3mac.py`）：

```
sh <skill>/scripts/h3mac.sh check                  # 引擎、模型、ffmpeg、可用記憶體與硬碟
sh <skill>/scripts/h3mac.sh caps                   # 這台會做哪些類型（JSON，給代理或前面的服務看）
sh <skill>/scripts/h3mac.sh setup                  # 第一次：同意模型授權，裝引擎與 ffmpeg、下載模型、轉 4-bit 文字編碼器（可以重跑）
sh <skill>/scripts/h3mac.sh plan h3job/manifest.json [--profile …]   # 每段的規格與估計時間（JSON），不生成
sh <skill>/scripts/h3mac.sh run h3job/manifest.json [--profile preview|quality] [--confirmed]
sh <skill>/scripts/h3mac.sh ui [--lan] [--open]    # 瀏覽器介面：http://127.0.0.1:7865/（--lan：自己的手機掃 QR code）
sh <skill>/scripts/h3mac.sh mcp                    # 給 Claude Code、Codex 等代理用的 MCP 伺服器（stdio）
```

不想寫 manifest 的話，用**本機介面**：七種工作都有表單、看得到進度、可以取消、紀錄裡能播放和重跑，手機也能開。
說明見 [docs/ui.md](docs/ui.md)。讓 AI 代理直接呼叫（和介面共用同一個佇列）見 [docs/mcp.md](docs/mcp.md)。

- 全部裝在 `~/h3`（要換地方設 `H3MAC_HOME`）：`minimax-h3-mac/`（引擎＋`.venv`）、`models/`、`bin/ffmpeg`。
- `setup` 第一步是模型授權（同上面 ComfyUI 版的說明，同一份紀錄）。全新安裝沒同意就不下載引擎和模型（沒有 `uv` 時會先裝它）；已經有權重的舊安裝只印一次
  重點、記為 existing-install，照常繼續。服務或 CI 代已同意的使用者跑 setup 時設 `H3MAC_ACCEPT_LICENSE=1`。
- `setup` 下載固定 commit 的上游引擎原始碼，套上 `h3-multimodal-colab/mac/engine-patches/` 的補丁，`uv sync --frozen`；
  模型用固定 revision 從 Hugging Face 下載（`HF_HUB_DISABLE_XET=1`，一般 HTTP 比 Xet 快），中斷了再跑一次會接著下載。
- `run`：一次只跑一段（有鎖，兩批不會同時吃記憶體）、全程 `caffeinate` 不讓 Mac 睡著、每 10 秒回報進度
  （正在第幾步、預估剩幾分鐘），做好一段就放進 `out/`，每支 mp4 都先用 ffmpeg 整支解碼過、確認有聲音才算成功。
  兩支以上的影片一樣要先給使用者看規格與**估計時間**，確認後加 `--confirmed`。
- 每一段的完整紀錄在 manifest 旁邊的 `.h3mac/<id>.log`（引擎輸出＋`/usr/bin/time -l`），
  引擎實際收到的參數在 `.h3mac/<id>.cmd.json`，各階段耗時在 `.h3mac/<id>.profile.json`。

## 兩個速度檔（`--profile`）

| | `preview`（預設） | `quality` |
|---|---|---|
| DiT 次數 | 4（引擎 `--steps 5`） | 8（`--steps 9`） |
| 480P、16:9、5 秒（864×480），實測 | 1.5 分鐘（快速路徑） | 6.9 分鐘 |
| 同上，`H3MAC_FAST_PATH=0` | 8.0 分鐘 | 13.8 分鐘 |
| 記憶體峰值（480P，實測） | 8.6 GB | 8.1 GB |
| 768×448、5 秒，實測 | 5.7 分鐘 | 10.8 分鐘（float32 VAE；bfloat16 約快 20 秒） |
| 拿來 | 試提示詞、構圖、動作方向 | 定稿 |

兩檔都是：INT8 DiT＋4-bit 文字編碼器＋Turbo v4 LoRA、不開 block cache、影片 VAE 用 bfloat16、一次串流一個區塊。
為什麼這樣選（數字見最後的實測）：

- Turbo v4 LoRA 的作者建議 4–8 步。4 步是最低：3 步的毛皮出現條紋；12 步比 8 步多 43% 時間，看不出差別。
- block cache 不開：4 步開了畫面變成雜訊、聲音出現固定的音調條紋；8 步開了快 32%，但成品變成另一支（和不開的 PSNR 只有 16 dB）、動作變少。
- 影片 VAE 用 bfloat16：解碼 74 秒 → 53 秒、記憶體峰值 13 GB → 8 GB，畫面和 float32 的 PSNR 42.9 dB、SSIM 0.986，肉眼看不出差別；聲音不受影響。
- 同一個 seed 換成 quality 會得到**另一支**比較細、動作比較多的影片，不是把 preview 放大。
- 每一段的聲音也檢查過：聲音長度和影片差不到 0.02 秒、平均音量 −11 到 −15 dB、頻譜是會變化的環境聲（沒有固定音調）。

## 每一種工作在 Mac 上

| manifest | Mac 版 | 為什麼 |
|---|---|---|
| `video` + `mode: "text"` | ✅ 生成 | 引擎的低記憶體路徑就是為這個做的 |
| `video` + `mode: "ref"`（**沒寫 mode 就是 ref**）：`@圖片N`、`@音訊N` | ✅ 生成 | 這個 fork 移植了 Ref2VA 的打包（和 diffusers 參考實作逐位元相同）。參考圖照 ComfyUI 預設縮到畫面面積（`match`），手機照片先依 EXIF 轉正；至少一張圖 |
| `video` + `mode: "ref"`：`@影片N`（參考影片） | ✅ 生成（慢） | 這個 fork 加了影片參考：24 fps 解碼（直拍影片轉正）、只取這一段的長度，文字編碼器每秒看 2 格。ComfyUI 把參考影片放到 768 短邊，直拍手機影片在 480P 5 秒旁邊會變成約 5.4 萬列，這台跑不動，所以縮到畫面的面積（約 3.1 萬列）。它的聲音自己算一個 `<Audio>`，排在聲音檔前面 |
| `video` + `extend` | ✅ 生成 | H3 Motion Context 的做法：原片最後 22 格（編成 7 個潛空間影格）釘在新片開頭、最後 1 秒的聲音結束在接點、原片最後一格當最後一張參考圖；生成後切掉開頭再接回原片。`out/<id>.mp4` 是完整版，`out/<id>_part.mp4` 是新的那段 |
| `video` + `mode: "frames"`（首格、尾格或兩張） | ✅ 生成 | 這個 fork 讓低記憶體路徑收圖片：串流的 4-bit 文字編碼器＋BF16 視覺塔，VAE 先把首尾格編好、放掉，才載入 DiT。results.json 會寫第一格／最後一格和圖片的 PSNR、SSIM |
| `video` + `drive_audio` | ✅ 生成 | 這個 fork 加了 `--drive-audio`：錄音編碼一次放進影片自己的聲音列，每一步都標成乾淨（t = 1）、不去噪，模型聽著它畫畫面；同一段錄音也當 `<Audio 1>` 參考（和 Colab 的 T8 lock_source 一樣）。成品的聲音就是原錄音。規則和 Colab 一樣（不能 frames／extend、≤ 15 秒） |
| `image`（文生圖；`inputs` 1–8 張就是改圖，第 1 張被改） | ✅ 生成 | 這個 fork 移植了 P-Image-OSS（PrunaAI）：同一顆 H3 DiT（INT8＋W8A8）加它的 LoRA、Qwen3-VL-4B 文字編碼器與連接層、它微調過的圖片 VAE 解碼器。規劃和 Colab 版同一個 `plan_picture`（`size`、`aspect`、`@圖片N`），8 個固定 sigma、沒有 CFG。和 diffusers（PyTorch）同 seed、同雜訊比：第一次 DiT 輸出差 4.5–11 %，文字編碼器與連接層差 1–2 %／0.1–0.6 %，構圖相同（見下） |
| `tts` | ✅ 生成 | 這個 fork 加了 `--audio-only`（不載影片 VAE、只寫 WAV）、`--ref-audio` 可以單獨用（音色參考）。32×32、和 Colab 同一套提示詞處理；權重是 setup 從 Ref2VA 轉的 4-bit 版（只給配音用）。Colab 是社群合併模型＋pika LoRA，這裡是官方 Ref2VA＋Ref2V Turbo，聲音不會一模一樣 |

**Ref2VA 畫面漂移（2026-12-21）**：目前公開的 Mac skill 在參考生成、延伸和鎖音時，preview 和 quality 都使用 Ref2V Turbo v0.1（4 步），主角可能往旁邊漂移。在一組 480×864 的對照中，使用相同參考圖、提示詞和 seed，v0.1 的橫向位移為 -182 px，LightX2V 的 Ref2V Turbo 4 步 v1.0 768p 為 -0.2 px（各一支影片）。若只需指定首格，可改用 `frames`，但這個模式不會自動接回原片，也無法鎖音。要試用 v1.0，請依[引擎手動轉換步驟](https://github.com/akari-sora/minimax-h3-mac/blob/mac-m6/docs/audio-jobs.md#ref2va-the-v10-768p-adapter)下載並轉換轉接器，再直接執行引擎，以 `--turbo-lora` 指定轉換後的目錄。skill 的配音仍使用 v0.1。

配音與鎖音實測（M6 24 GB 與 M5 Ultra 256 GB；同一台同一段時間內各跑 3 次取中位數，另註的除外；不是剛建快取後的第一次）：

| 工作 | M6 24 GB | M5 Ultra 256 GB | 成品 |
|---|---:|---:|---|
| 配音一句（5.1 秒，17 字），引擎原樣指令＋解畫面 | 64.3／64.7 秒（2 次） | | |
| 配音一句，這版的指令（4-bit DiT 常駐、不開剖析器、融合核心） | **15.5 秒** | **6.1 秒** | 4 種聲音、2 個 seed：whisper 逐字對（數字寫法 9／九 不算錯），DNSMOS SIG 2.7–3.6（小女孩喊叫那句最低）；開頭「嗯。」38／38 句都切得到 |
| 配音一句，沒有 4-bit 版時（BF16 DiT） | 39.6 秒 | | 同一套 WAV（md5 相同）|
| 配音 15 秒（63 字） | 31.5 秒（原樣 78.0 秒） | 11.9 秒 | 字錯率和原樣 BF16 一樣（0.063，同樣 3 個同音字） |
| 配音＋一條參考聲音 | 24.4 秒（1 次） | | 和參考聲音的相似度 0.76–0.78（不給 0.47–0.69，換人 0.06–0.35） |
| 鎖音 480×864、5.15 秒、只有文字 | 397 秒（原樣 512 秒，1 次） | 63 秒（原樣 150 秒） | 聲音就是錄音（相關 0.99998）；SyncNet 位移 0、信心 5.8–6.0，不鎖、把錄音配上去的對照 4.7–5.5 |
| 鎖音＋一張參考圖（側臉 3/4） | 417 秒（只換成同結果的開關，1 次） | | 位移 0；側臉 SyncNet 本來就低（約 4），鎖不鎖差不多 |

- 切開頭的「嗯。」：停頓裡一個 30 毫秒以內、後面又安靜 0.25 秒以上的喀聲，不算台詞開始（2026-12-21）。
  63 句配音裡只有 1 句的切點因此改變（4-bit、seed 3：1.28 → 1.94 秒），切完開頭不再是喀聲加 0.63 秒的空白；
  whisper 在新舊兩個切點後都讀出整句。
- 參考生成（圖片、參考聲音、參考影片、延伸）也從磁碟讀 AdaLN 表，不再每支重建（M5 Ultra 2.1 秒、M6 5.5 秒）；
  成品逐位元相同。`warm-cache` 會先建好兩張表（只有圖片、帶參考聲音），唯讀的快取也有。

生圖實測（8 次 DiT、seed 固定、暖機後；`run` 會照這些數字估時間）：

| 工作 | 24 GB M6（區塊串流） | 256 GB M5 Ultra（整顆 DiT 常駐） | 記憶體峰值 |
|---|---:|---:|---:|
| 文生圖 1K（1024×1024，1,061 列） | 27.4 秒（留 10 GB 區塊 24.0 秒，峰值 12.5 GB） | 7.0 秒 | 8.1 GB／20.5 GB |
| 文生圖 2K（2048×2048，4,135 列） | 79.8 秒 | 17.4 秒 | 8.1 GB／21.4 GB |
| 文生圖 2.7K（2720×2720，7,262 列） | 193.7 秒（預取修正前） | | 8.1 GB |

- 24 GB 欄是引擎的預取修正（區塊讀檔和計算真的重疊）之後：1K 43.4 → 27.4 秒、2K 104.2 → 79.8 秒（md5 相同）；連續 4 張 1K（含一張 3,049 列的改圖）同一個引擎 156.4 秒，分開跑 215.9 秒，峰值 13.55 GB。
- 同一台 M5 Ultra 上，diffusers＋PyTorch（MPS、BF16 整顆常駐、峰值 86 GB）每張 1K 5.6 秒、2K 22.3 秒（另加 17.7 秒載入）；
  這裡 2K 一張 17.4 秒（含全部載入），每次 DiT 1.55 秒對 2.31 秒。
- W8A8 讓投影層比 BF16 快 1.7–2.8 倍（M5 Ultra／M6）；24 GB 的 Mac 上每步大多是在算，不是在讀檔。
- 圖片 VAE 解碼器用 W8A8＋一次 16 塊：2K 解碼 9.9 秒 → 2.9 秒，和 BF16 的 PSNR 54 dB；轉好的權重存在 `cache/image-vae`，之後直接讀（逐位元相同）。
- DiT 的 fc2 分成 2 段 K 各算、最後精確加總（引擎 `--w8a8-fc2-split-k 2`），輸出逐位元相同。

更正：較早一次量測寫的「485 → 427 秒」是提示詞檔遺失、用空提示詞跑出來的；同一組開關用真正的提示詞是 511.5 → 461.7 秒（M6，各 1 次，md5 相同），有參考圖 473.9 → 417.2 秒。數字以這裡為準。

參考生成與延伸實測（2026-12-22 以前的指令；一張參考圖現在約 4.5 分鐘，見「preview 的快速路徑」一節。480P 直式 480×864、5 秒、preview 4 步；參考是 iPhone 直拍照，存成橫的、EXIF 轉 6）：

| 工作 | 每步 | 總時間 | 記憶體峰值 | 成品 |
|---|---:|---:|---:|---|
| 一張參考圖 | 108 秒 | 9.3 分鐘 | 7.5 GB | 臉、帽子、鬍子、衣服都像照片，有說話聲 |
| 一張參考圖＋一段參考聲音 | 103 秒 | 8.9 分鐘 | 7.5 GB | 說話的基頻 148 Hz，參考聲音 147 Hz（不給聲音時 211 Hz） |
| 延伸前一支（兩張參考圖＋釘住的開頭） | 138 秒 | 12.8 分鐘 | 8.3 GB | 新片第一格接著原片最後一格，說話聲接得上；接好 9.42 秒、新的部分 4.25 秒 |
| 一張參考圖＋一支 5 秒 480×864 有說話聲的參考影片 | 316 秒 | 29 分鐘 | 13.3 GB | 影片裡的書桌、窗、檯燈和畫畫的動作，換成照片裡的人；有說話聲。參考影片的 VAE 編碼就要約 5.5 分鐘 |
| 一張參考圖＋一支 3 秒的參考影片（聲音關掉，從網頁送） | 192 秒 | 18 分鐘 | 10.2 GB | 影片裡漫畫店的燈、冷氣、店面，換成照片裡的人接過漫畫翻開 |

（Turbo v4 LoRA 是 FL2VA 用的，用在 Ref2VA 上整個畫面會有紅綠條紋，所以參考生成改用 Ref2V Turbo。）

skipped 的那一段會寫進 `out/results.json`（`"status": "skipped"` 和 `"reason"`），其他段照跑；這台不做的類型（例如 `image`）另外標 `"unsupported": true`，前面的服務可以把它和失敗分開算。`h3mac.sh caps` 印出這台現在會做哪些類型（`types.<類型>.ok`，不行的附 `reason`），只看檔案、不載模型。
引擎做不到、但照樣生成的地方一律寫成 `warning`，不會默默改掉：

- `intensity` 不是 `off`：動作 LoRA 只有 ComfyUI 版有，這一段照 off 生成。
- 有寫 `model_set`：Mac 版只有一組權重，兩個選項都用它。
- `fast: false`：這一段改用 quality 的步數。
- `seconds`：引擎把影格數補到 17n+5（5 秒＝124 格＝5.17 秒）；差超過 0.25 秒會註明實際長度；短於 5 秒沒有驗證過。
- `resolution: "1080P"`：超過 H3 的畫布上限（768×1344 像素），skipped。
- 720P、或超過 5 秒：跑得動（M6、24 GB 各量過一次 preview：720P／5 秒 17 分鐘、480P／10 秒 11 分鐘，峰值都不到 10 GB，
  沒有用到 swap）。成品畫質只在 480P／5 秒仔細驗證過，這種段落會帶一個 warning。
- 沒給 `seed` 就隨機挑一個，寫進 `results.json`，要重現就照填。

## 排錯（Mac）

| 症狀 | 處理 |
|---|---|
| `xcode-select: note: No developer tools were found` | 用了系統的 `python3`／`git`。改用 `sh h3mac.sh …`，不用裝 Xcode |
| `check`：記憶體可用不到 17 GB | 關掉瀏覽器、其他模型或大型 App 再跑；生成時記憶體峰值約 8–9 GB |
| `已經有一批在跑` | 24 GB 一次只能跑一段：等前一批做完（看 `.h3mac/<id>.log`） |
| 某一段 `error` | 看 `out/results.json` 的 `error` 和 `.h3mac/<id>.log` 的最後幾行，只重送那一段（做好的會自動跳過） |
| 下載中斷 | 再跑一次 `setup`，會接著下載；同一個檔案失敗兩次就會停下來回報 |

## 實測（2026-12-18，Mac mini、Apple M6（12 核 GPU）、24 GB、macOS 27.3）

同一個提示詞（上游 `examples/int8-turbo-768x448` 那支狐狸）、seed 42、768×448、5 秒（124 格）。時間是 `/usr/bin/time -l` 的整段時間，
記憶體是它的 peak memory footprint；swap 沒有增加過（bfloat16 VAE 那幾次開始前留有頭尾格測試剩下的 1.2 GB，跑的過程沒有變多）。
同樣設定在這台 Mac 上重跑兩次輸出完全一樣（PSNR 無限大），所以下面的差別都來自設定本身。

| 設定 | DiT 次數 | 每次 | 整段 | 記憶體峰值 | 看過畫面與聲音 |
|---|---:|---:|---:|---:|---|
| 8 步（上游食譜，float32 VAE） | 8 | 70.0 秒 | 650 秒 | 13.2 GB | 構圖與動作和上游 M4 Pro 的範例一樣（像素不同：PSNR 18.6 dB）；M4 Pro 要 1,378 秒 |
| 4 步（float32 VAE） | 4 | 70.7 秒 | 373 秒 | 13.4 GB | 乾淨、比較軟、動作少一點 |
| **4 步＋bfloat16 VAE（preview）** | 4 | 68.5 秒 | **343 秒** | **7.9 GB** | 和 float32 VAE PSNR 42.9 dB，看不出差別 |
| 3 步 | 3 | 70.6 秒 | 302 秒 | 13.4 GB | 毛皮有條紋，不用 |
| 12 步 | 12 | 69.9 秒 | 929 秒 | 13.7 GB | 和 8 步看不出差別 |
| 8 步＋block cache | 8（4 次用快取） | 平均 43.5 秒 | 439 秒 | 13.9 GB | 變成另一支、動作少 |
| 4 步＋block cache | 4（2 次用快取） | 平均 43.9 秒 | 266 秒 | 14.0 GB | **壞掉**：畫面雜訊、聲音有固定音調條紋 |
| 8 步、BF16 文字編碼器 | 8 | 70.0 秒 | 656 秒 | 15.5 GB | 不同但沒有比較好，不用 |

只跑 2 次 DiT 的篩選（每次的秒數才是重點）：

| 設定 | 每次 | 結論 |
|---|---:|---|
| 基準（每次載 1 個區塊、記憶體上限 16 GB、guard 開），跑兩次 | 70.7／71.1 秒 | |
| 每次載 2／4 個區塊 | 71.4／71.0 秒 | 沒差 |
| 記憶體上限 19／12 GB；關掉 guard | 71.3／70.8／70.3 秒 | 沒差（峰值都在 13 GB 左右，上限沒有作用） |
| MLX 0.32.5（macOS 27 版） | 79.2 秒 | 慢 12%，留在鎖定的 0.32.0 |
| 預讀下一個區塊（`F_RDADVISE`） | 74.1 秒 | 慢 5%，不用 |
| 864×480（480P） | 92.5 秒 | `H3MAC_FAST_PATH=0` 時 480P 的估計用這個數字；preview 整段實測 480 秒（估計 8 分鐘） |
| 864×480、10 秒（243 格） | 250 秒 | 峰值 10.1 GB，沒有 swap；只看時間與記憶體 |
| 1280×704（720P）、5 秒 | 290 秒 | 峰值 10.9 GB，沒有 swap；只看時間與記憶體 |

### preview 的快速路徑（2026-12-20）

純文字、864×480 或 480×864（480P 的 16:9、9:16）、5 秒（124 格）的 preview 改走快速路徑（只開放實測過的這兩種）：pDMD 兩步 LoRA，第一次 DiT 在 448×256（直式 256×448）草稿上跑；W8A8 投影；多一次只推進聲音的 DiT（不帶畫面列）；外加一組輸出逐位相同的加速開關。

同場交錯實測，864×480、5 秒、seed 43，每組 3 次：

| | 狐狸 | 語音 |
|---|---:|---:|
| 4 步 preview | 443.1 秒 | 443.9 秒 |
| 快速路徑 | 113.2 秒 | 113.0 秒 |
| 倍數 | 3.91 倍 | 3.93 倍 |

另外兩項：
- 再加 VAE W8A8 fused 和 6 GB DiT 快取，約 104 秒，峰值約 10 GB。
- 第一次用這組設定要建快取，約多 5 秒。

**引擎 v0.3.0 對照實測**　狐狸提示詞、seed 43、864×480、含立體聲，不開 profiler，每個指令先暖機一次，再同機交錯跑原始與快速指令各三次，取中位數；M6 24 GB 每次都從硬碟讀權重。兩組使用不同採樣法，成片不同。每組重跑都得到相同的檔案。

| 機器 | 原始 Turbo-v4 四步 | 快速路徑 | 時間比 |
|---|---:|---:|---:|
| M6 24 GB | 427.84 秒 | 85.20 秒 | 5.0 倍 |
| M5 Ultra 256 GB | 118.86 秒 | 18.19 秒 | 6.5 倍 |

這裡計時的是引擎程序，含載入和輸出 MP4。較早的表格使用不同的快速參數；引擎 v0.2.0 公布的 4.82 倍和 5.93 倍開著 profiler，不能和這張表比較。詳見[兩台 Mac 的逐次數據、參數與重現方式](https://github.com/akari-sora/minimax-h3-mac/blob/mac-m6/docs/fox-benchmark.md)。

品質：
- 語音品質評分（DNSMOS，模型評分）跟 4 步持平；語音辨識全對；SyncNet 量到的口型偏移相同。
- 畫面構圖跟 4 步不同：pDMD 傾向近景加淺景深。

#### 快速路徑要的兩份權重

`setup` 第 ⑤ 步會準備：下載 pDMD LoRA（1.4 GB），再在這台把 FL2VA 的 DiT 轉成 W8A8 區塊（19 GB）。
- 這次下載的 LoRA 核對 sha256，不對就刪掉。本來就在的檔案只看有沒有缺，不重新核對。
- 轉好的區塊和 M6、M5 Ultra 上做的 sha256 表比對。其他晶片（M1–M4）沒有試過，算出來可能差一點：檔案完整就照樣使用，並印出警告。
- 硬碟剩不到 25 GB（參考生成的模型還沒下載時是 93 GB）會跳過轉換，騰出空間後再跑一次 `setup`。

只想單獨做這一步，用這幾個指令（轉換中斷時，刪掉 `.part` 再做一次；已經有不完整的 `H3-W8A8-hadamard` 時，先刪掉那個資料夾）：

```sh
H="${H3MAC_HOME:-$HOME/h3}"
"$H/minimax-h3-mac/.venv/bin/hf" download pdmd2026/pdmd_2NFE_lora lora_model_0.safetensors \
  --revision 3bc1bf125da77483a5d7819dae6b745b0404dadf --local-dir "$H/models/pdmd/2nfe"
"$H/minimax-h3-mac/.venv/bin/python" "$H/minimax-h3-mac/scripts/convert_int8_w8a8.py" \
  --transformer "$H/models/MiniMax-H3-MLX-Argus-Calibrated-INT8" --out "$H/models/H3-W8A8-hadamard.part" &&
  mv "$H/models/H3-W8A8-hadamard.part" "$H/models/H3-W8A8-hadamard"
```

- 缺任一個、或設定 `H3MAC_FAST_PATH=0`，preview 就照舊跑 4 步。
- 沒有 `H3-W8A8-hadamard` 時，480P 面積以內的頭尾格、參考圖、`quality` 只用逐位相同的開關，生圖（P-Image-OSS 的 LoRA 路線）會跳過。

其他片段（頭尾格、參考圖、`quality`、其他尺寸、更長的片段）的步數和 LoRA 不變，改用快速路徑的引擎開關：
- 輸出逐位相同的開關：都用。6 GB 的 DiT 快取只給 16,195 列以內的片段（480P、5 秒，加一張參考圖和 5 秒聲音）。
- 有損（不是逐位相同）的兩項，W8A8 的 DiT 和影片 VAE 的 W8A8 fused 解碼：只用在 480P 面積以內。
- 有參考影片的片段、延伸：開關不變。
- `H3MAC_FAST_PATH=0`：全部關掉，指令和以前一樣。
- 自己發聲的片段（鎖音、延伸、配音除外）整支調到 -16 LUFS、真峰值最高 -1 dBTP；不走快速路徑的最多放大 20 dB，免得底噪一起變大。
  results.json 的 `audio_before_gain` 是調整前的音量；放大超過 35 dB 會有 warning。
- 換引擎版本後，快速路徑的第一支要重建 AdaLN 快取，多約 3 秒（M6、24 GB 實測）。

M6、24 GB 實測（2026-12-22，沒註明的都是 5 秒，seed 43，各 1 次；整段＝引擎含載入，開著 profiler（這個 skill 平常就開），參考圖用 v0.1 的 Ref2V Turbo）：

| 工作 | 每次 DiT | 整段 | 記憶體峰值 |
|---|---:|---:|---:|
| 第一格，480P preview | 52.5 秒 | 244 秒 | 12.2 GB |
| 頭尾格，480P preview | 57.0 秒 | 266 秒 | 12.2 GB |
| 純文字，480P quality | 48.4 秒 | 415 秒 | 9.3 GB |
| 一張參考圖，480P preview | 58.7 秒 | 267 秒 | 10.6 GB |
| 九張參考圖，480P preview | 102.9 秒 | 484 秒 | 8.7 GB |
| 純文字，480P、10 秒 preview | 147.7 秒 | 644 秒 | 9.9 GB |
| 純文字，720P preview | 210.2 秒 | 1,002 秒 | 9.8 GB |
| 純文字，直式 480×864 preview（快速路徑） | | 91 秒 | 9.3 GB |

八次的 swap 都沒有增加。720P 的畫格和聲音跟以前的指令完全相同（M5 Ultra 比對）；480P 的畫面不是逐位相同。

時間花在哪（2 次 DiT 的剖析）：線性層 55%、attention 28%、從 SSD 載入區塊約 1%；影片 VAE 解碼 float32 74 秒、bfloat16 53 秒；文字編碼器 8 秒。

沒有量的兩個開關：`--dense-dequant-profile` 只作用在沒有掛 LoRA 的層（`dit.py` 的 `lora is None`），掛了 Turbo 之後一層都不會用到；
`--cache-text-conditioning` 省的是 token refiner，整段只佔約 0.1 秒。

頭尾格（`mode: "frames"`），864×480、5 秒、preview（4 次 DiT），首尾格是先前一支純文字影片的第 0 格與第 123 格：

| 工作 | 整段 | 記憶體峰值 | 第一格／圖片 | 最後一格／圖片 |
|---|---:|---:|---|---|
| 純文字（對照） | 480 秒 | 8.6 GB | | |
| 只有首格（I2VA），4-bit 文字編碼器 | 504 秒 | 12.2 GB | PSNR 32.4 dB、SSIM 0.861 | |
| 只有首格（I2VA），BF16 文字編碼器 | 508 秒 | 14.3 GB | PSNR 32.3 dB、SSIM 0.861 | |
| 首格＋尾格（FL2VA） | 537 秒 | 13.0 GB | PSNR 32.6 dB、SSIM 0.875 | PSNR 34.1 dB、SSIM 0.900 |
| 首格＋尾格，經 `h3mac.sh run`（seed 7） | 541 秒 | 12.2 GB | PSNR 33.5 dB、SSIM 0.898 | PSNR 33.9 dB、SSIM 0.907 |
| 只有尾格（L2VA），1920×1080 的圖，經 `h3mac.sh run`（seed 11） | 511 秒 | 12.9 GB | | PSNR 33.9 dB、SSIM 0.904 |

都沒有用到 swap；聲音長度和影片一致（5.15／5.16 秒），頻譜有提示詞裡的碰撞聲和兩句台詞。
比畫面大的圖（例如 1920×1080 或手機照片）會先照引擎的規則調成畫面大小（首格拉伸、尾格等比放大後裁中間），
所以視覺塔的列數固定（480P 一張 405 列），不會因為原圖大而變多；JPEG 的 EXIF 旋轉也會先轉正。
只量過 480P、5 秒、preview；頭尾格的 quality、720P、9:16、超過 5 秒都還沒驗證。
4-bit 和 BF16 文字編碼器出來的畫面看不出差別，所以用 4-bit（少 2 GB）。峰值比純文字高，是因為 VAE 要用 float32 先把首尾格編好；那時 DiT 還沒載入。
