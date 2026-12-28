# manifest.json

放在工作資料夾裡；`inputs`／`voices`／`first`／`last`／`extend` 的路徑都**相對於 manifest 所在的資料夾**。
成品下載到同一個資料夾的 `out/<id>.<副檔名>`，總結在 `out/results.json`。

**`jobs` 只放使用者要的東西**：要一支影片就只有一個 job，不用湊圖片、配音或多支影片。最小的清單長這樣：

```json
{
  "gpu": "L4",
  "jobs": [
    {"id": "shot01", "type": "video", "mode": "text",
     "prompt": "...", "seconds": 5, "aspect": "9:16", "resolution": "480P"}
  ]
}
```

下面這份是**欄位示範**，把每一種工作（圖片、編輯、影片、延伸、頭尾格、配音）各寫一次給你看寫法，
**不是每批都要照這個數量做**：

```json
{
  "gpu": "L4",
  "stop_on_error": false,
  "jobs": [
    {"id": "cast_lin", "type": "image",
     "prompt": "A clean character sheet photo ...",
     "aspect": "9:16", "size": "2K", "seed": 1},

    {"id": "frame01", "type": "image",
     "prompt": "Edit <Picture 1>. The girl from @圖片1 sits at the reading table of @圖片2 ...",
     "inputs": ["inputs/lin.png", "inputs/library.png"], "aspect": "9:16", "size": "2K"},

    {"id": "shot01", "type": "video", "mode": "ref",
     "prompt": "subject_definitions:\n<Subject 1> is the girl from @圖片1 ...",
     "inputs": ["inputs/lin.png", "inputs/library.png"],
     "seconds": 10, "aspect": "9:16", "resolution": "720P", "intensity": "off", "fast": true},

    {"id": "shot01b", "type": "video", "mode": "ref", "extend": "shot01",
     "prompt": "...", "seconds": 8, "aspect": "9:16", "resolution": "720P", "intensity": "low"},

    {"id": "shot02", "type": "video", "mode": "frames",
     "first": "@frame01", "last": "inputs/end.png",
     "prompt": "...", "seconds": 6, "resolution": "720P"},

    {"id": "line01", "type": "tts", "voices": ["inputs/lin_voice.wav"],
     "prompt": "subject_definitions:\n<Subject 1> ...\n<Audio 1> is the voice-timbre reference for <Subject 1> (S1). ..."}
  ]
}
```

## 欄位

沒列在這裡的欄位名會被擋下（例如把 `extend` 寫成 `extends`），整批不會開始；最外層也一樣，只認得 `jobs`、`gpu`、`stop_on_error`、`model_set`、`model`、`install_pictures`、`name`。想留自己的註記（工作裡或最外層），名稱用 `_` 開頭，例如 `"_note": "第三場"`。

| 欄位 | 用在 | 說明 |
|---|---|---|
| `id` | 全部 | 英數、`-`、`_`；也是輸出檔名 |
| `type` | 全部 | `image`／`video`／`tts` |
| `prompt` | 全部 | 見 prompt-guide.md。**素材用 `@圖片N`／`@音訊N`／`@影片N` 點名**，N＝它在 `inputs` 裡同類素材的順序（從 1 開始）；程式會換成 H3 的 `<Picture N>` 並接上 |
| `inputs` | image、video(ref) | 圖片／影片／聲音檔，順序有意義 |
| `aspect` | image、video | `auto`、`9:16`、`16:9`、`1:1`、`4:3`、`3:4`、`21:9` |
| `size` | image | `1K`、`1.3K`、`1.6K`、`2K`（預設）、`2.7K` |
| `mode` | video | `ref`（預設）、`frames`、`text` |
| `first`／`last` | video(frames) | 首格／尾格圖片，至少一張 |
| `from_clip` | video(frames，只有 Mac 版) | `true`＝首格是前一支片子的最後一格（一段接一段往下拍）。畫面每接一次會軟一點，寫了就多補一些細節。只在沒有尾格、5.5 秒以內的 `preview` 有作用（其他的不會軟這麼多，照舊）。不寫＝`false`：一般的照片或圖片 |
| `extend` | video(ref) | 前面某個 job 的 `id`（同一批），或一支影片檔路徑。要接得最順，就用沒再剪過、尺寸相同的原檔 |
| `extend_from` | video(ref，只有 Mac 版) | 不寫＝`pixels`：釘住原片最後幾格畫面來接，接點最穩，亮度和顏色也會自動對上原片。`latent`：從原片留下的原始畫面資料接，比較清楚也比較快，但大約八次有一次接點會跳一下，自動檢查不一定抓得到，拍完要自己看接點 |
| `drive_audio` | video（`ref`、`text`；**不能用 `frames`**） | 鎖音用的錄音檔（≤ 15 秒）。提示詞裡的 `@音訊1` 就是它；影片長度自動等於錄音長度；成品聲音＝原錄音。不能和 `extend`、`inputs` 裡的聲音檔同時用。要從一張圖開始鎖音：用 `ref` 模式，把那張圖放進 `inputs`、提示詞用 `@圖片1` 指它 |
| `seconds` | video、tts | 2–15。**TTS 建議不填**：程式依台詞字數自動算（4.6 字／秒＋開頭祭品的時間），多給的秒數會變成開頭的含糊音 |
| `resolution` | video | `480P`、`720P`、`1080P` |
| `intensity` | video | `off`（預設）、`low`、`mid`、`high`，判準見 SKILL.md |
| `fast` | video | `true`（預設，8 步）／`false`（12 步）。Mac 版：`false`＝`quality` 的 8 步，`true` 和不寫一樣，由片段自己選做法 |
| `quick` | video(text，只有 Mac 版) | `true`＝比較快的試拍，時間約少三分之一。臉上可能有小黑點或深色筆畫，聲音底下有低沉的轟聲，台詞可能燒成字幕。只用在 480P 的 16:9 或 9:16、5 秒的 `preview`，其他片段照平常的做法並註明。不寫＝`false` |
| `steps` | video(text，只有 Mac 版) | 畫面走幾步（DiT 跑幾次）：`2`、`4` 或 `8`。不寫＝照平常：`preview` 5～10 秒走兩步、其他長度四步，`quality` 八步。`4`：比兩步慢；不會把台詞從畫面的提示詞拿掉，有人說話時可能出現字幕。`2`：片段不能走兩步時不做，不會改用別的步數。`8`：和 `"fast": false` 相同。和同一個工作的 `fast`、`quick` 或 `--profile quality` 矛盾時，這一段跳過並寫明原因。`results.json` 的 `nfe` 就是這個數字（那裡的 `steps` 會多 1） |
| `model_set` | video（也可寫在 manifest 頂層，當整批預設） | `default`（預設：社群客製化組）／`official`（Comfy-Org 官方權重；參考與純文字用 Ref2VA 組、頭尾格用 FL2VA 組，MysticXXX 移除）。換了什麼、下載多少、畫質差異見 `official.md`。整批都是 `official` 時不下載社群主模型 |
| `model` | 全部（也可寫在 manifest 頂層，當整批預設；只有 Mac 版） | 這一段用哪一組模型：`official`（預設，官方模型），或這台用 `setup --model` 做好的社群模型組，例如 `v3`。一組可以換影片模型、文字編碼器和生圖的文字編碼器，沒有的部分用官方的；換了影片模型的一組，圖片也畫在那個模型上。工作裡寫的優先，再來是頂層，再來是環境變數 `H3MAC_MODEL`（整個安裝的預設）。那一組不齊時這一段會跳過並寫明少什麼，不會偷偷換成官方模型。有哪些、齊不齊看 `h3mac.sh caps` 的 `models`；做法見 localguide.md 的「社群模型組」。和 `model_set` 無關：那是 Colab／ComfyUI 的欄位 |
| `voices` | tts | 參考聲音，≤ 3，對應 `<Audio 1..3>` |
| `lead_in` | tts | 預設 `true`：自動在第一句前加一句「嗯。」再切掉（見 prompt-guide.md 的 TTS 一節）。只有在你自己已經處理好開頭時才設 `false` |
| `seed` | 全部 | 不給就隨機；要重現就固定 |
| `pronounce` | tts（只有 Mac 版） | 讀音對照表 `{"寫法": "讀法"}`：只換**念出來的台詞**（轉簡體之後，長的先換），提示詞其他部分不變。用在模型會念錯的名字、品牌、罕用字，例：`"pronounce": {"犇鑫": "奔新"}`。寫法和讀法都要是文字，格式不對這一句會被跳過並寫明原因。詳見 prompt-guide.md 的 TTS 一節 |
| `timeout` | image、video（Colab 和本機 ComfyUI；Mac 版沒有作用） | 這一段最多等幾秒，不寫＝圖片 900、影片 2400 |

## 一批的順序與 `@id`
同一批依序執行。任何檔案欄位（`inputs`、`first`、`last`、`voices`、`extend`、`drive_audio`）都可以寫 `@<id>`，
意思是「**用這一批裡前面那個 job 的成品**」：例如先生 `frame01` 這張圖，再讓 `shot02` 用 `"first": "@frame01"`。
被引用的 job 一定要排在前面而且成功，否則這一段會失敗（其他段照跑）。
這樣「分鏡圖 → 影片 → 配音」整條可以一次開機做完。
