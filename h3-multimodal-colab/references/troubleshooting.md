# 排錯

先跑 `python scripts/h3run.py check`，看三件事：colab 指令在不在、有沒有登入、剩幾點。

## 一定要記得的：沒關的 GPU 會一直扣點
- `h3run.py run` 順利做完時，GPU 先留 15 分鐘（`--idle-minutes`）等下一批，由本機的獨立計時器到時自動 `stop`；失敗或中斷的批次馬上 `stop`。計時器的紀錄在 `~/.config/h3skill/keep/<session>.log`。
- 本機程式被強制中斷、電腦睡著、網路斷掉時，**遠端那台不會自己停**。回來第一件事：
  ```
  python scripts/h3run.py sessions
  python scripts/h3run.py stop --all
  ```
- 對話結束前，確認 `sessions` 是空的。

## 安裝與登入
| 症狀 | 原因與處理 |
|---|---|
| `No module named 'termios'`（Windows） | colab-cli 的互動終端只支援 Linux／macOS。安裝腳本會打補丁；手動處理：重跑 `install/install.ps1` |
| `WebSocketConnectionClosedException: socket is already closed`（Windows） | colab-cli 0.7.5 的問題。安裝腳本固定裝 **0.7.4** |
| `colab` 指令跑起來先去檢查更新、卡住 | `~/.config/colab-cli/settings.json` 寫 `{"enable_update_check": false}`（安裝腳本會寫） |
| 登入後 `redirect_uri_mismatch` | 一定要用 `colab_login.py`（它用 colab-cli 自己的 client 與 redirect），不要自己拼網址 |
| `invalid_grant` | 授權碼只能用一次、幾分鐘內有效：重跑 `colab_login.py url` |
| 換帳號 | 刪掉 `~/.config/colab-cli/token.json` 再登入 |

## 開機
| 症狀 | 處理 |
|---|---|
| 點數夠卻分配不到 GPU | 尖峰時段常見。等幾分鐘再試，或改 L4／G4。**不要改 A100**（貴很多） |
| GPU 名字打錯 | colab-cli 會默默開成 A100。`h3run.py` 只接受 L4、G4、A100、H100 |
| `GPU capability ... cannot run the int8 H3 model` | 拿到 T4（太舊），換 L4 以上 |
| `沒有登入`／`401` | token 過期或被撤銷：重跑登入 |

## 生成
| 症狀 | 處理 |
|---|---|
| 一段影片失敗，其他成功 | 看 `out/results.json` 那一段的 `error`；只重送那一段（可加 `--session` 沿用還開著的機器） |
| 畫面上有燒進去的字幕 | 提示詞太短：照 prompt-guide 寫滿 350–500 字的 `detailed_description`。Mac 版 5～5.5 秒的純文字和 5.5 秒以內、只有首格的 preview 會自動把台詞從畫面的提示詞拿掉：說出口的話要寫在 `<d>[語言] …</d>` 裡它才認得準 |
| 螢火蟲、燈串這類成群的小亮點變成規則的點狀或細條紋 | Mac 版的已知限制：官方模型和 V3、兩步和四步、480P 和 720P 都出現過，原因還沒找到。多走幾步或改 720P 都不保證避開；換一個 `seed` 可能有用（光點大、分得開的那兩支沒有），但兩步的六支螢火蟲（兩種模型各三個種子）全都有，有的很淡。做好先看過再用 |
| V3 沒有照中文描述拍，變成有人在房間裡說話，或把那句話印成字幕 | V3 常把直接寫的中文當成台詞。在描述前面加 `畫面：`；有人說話（引號裡的台詞）的片子不要加。寫英文沒有這個問題 |
| 用參考圖生成的影片，把描述念了出來 | 描述寫了中文（480p、Ref2V Turbo 4 步，沒有台詞的 25 支裡有 23 支念出來）。加一句「沒有人說話」沒有用（試了兩支）。本文改寫英文，只有台詞用原文放進 `<d>[語言] …</d>`：沒有台詞的 50 支都沒發現念出描述（同一個揮手場景的 3 支，有一聲短短的招呼） |
| 人不像參考照片 | 提示詞裡的人物描述跟參考圖不一致；照圖寫外觀 |
| 動作很少、像照片在晃 | 動作戲把 `intensity` 調高（low→mid→high） |
| 對話戲表情誇張、人亂動 | `intensity` 改回 `off` |
| 開頭的台詞被吃掉 | 第一句前加短的語氣詞，或那句單獨重錄 |
| 圖片長文字變成亂碼 | P-H3 的已知限制：字放短、用引號 |
| `that job has not produced a file` | `@id` 指向的 job 排在後面或失敗了 |
| `找不到參考素材 @圖片N` | N 超過 `inputs` 裡那一類素材的數量（圖片、影片、聲音各自從 1 數） |
| log 寫 `inputs not mentioned ... are not used` | 參考生成只用提示詞裡點到名的素材：沒寫 `@圖片N` 的那張不會送進去 |
| `graph check failed before posting` | 組出來的工作流有斷線或不該有的節點，**沒有送出、沒有花 GPU**。跑 `python scripts/selftest_graph.py` 看是哪一種；`workflows/` 的檔案被換過就換回 repo 的版本 |
| `the graph ComfyUI ran is not the planned one` | 生成完讀回 ComfyUI 實際跑的工作流，發現參考、秒數或 LoRA 沒接對：成品不可信，重送那一段 |
| 延伸的成品只有新的那一段，`warning` 寫「接回原片失敗」 | ffmpeg 接片失敗（通常是原片格式怪）：新的那段還在，可以自己接，或換一支原片 |
| `找不到 ffmpeg` | 延伸影片、參考影片需要它；Colab 上本來就有，本地版請安裝 |
| 進度一直停在 `models` | 第一次要下載約 50–60 GB，L4 上通常 1–3 分鐘；超過 15 分鐘看 Hugging Face 狀態 |

## 開機就失敗：`Length Required`（HTTP 411）
`h3run.py run` 在 assign（要 GPU）那一步報 `ColabRequestError ... Length Required`：某些網路環境（例如經過代理）會拒絕沒有內容的 POST。
重跑一次補丁就好（不會重複補）：`python <repo>/install/patch_colab_cli.py`，看到 `client.py` 顯示「已補丁」或「已經補過」再重送。
這一步失敗時不會開機，也不會扣點數。

## 想看遠端的完整紀錄
```
colab exec -s <session> -f <一個只有 print(open('/content/h3job/remote_job.log').read()[-5000:]) 的檔案>
```
ComfyUI 的紀錄在 `/content/comfyui.log`；每個工作送了什麼、哪裡出錯，在 `/content/h3job/remote_job.log`。

## 檔案回傳
- 預設用 `colab download` 一個一個抓（圖片、短片、配音都很小）。
- **不要**把影片轉成文字印在 log 裡傳回來，會慢幾十分鐘而且一直扣點。
- 檔案很多或很大時：如果你（Agent）本身有連 Google 雲端硬碟，可以讓遠端先把 `out/` 複製到雲端硬碟再用你的連接器取。
  這需要在 Colab 上授權雲端硬碟（`colab drivemount` 會在 VM 上跳出瀏覽器授權，10 分鐘內要完成），所以只在真的需要時才用。

## 參考過的前人經驗
- bockybocky/colab-gpu-runner（MIT）：Windows 上固定 0.7.4＋補丁、短 exec 比長 exec 穩、結束一定檢查殘留 runtime、不要用 log 傳檔。
- Google 的 google-colab-cli（Apache-2.0）：登入流程（client、scope、redirect）照它的 `auth.py`。
