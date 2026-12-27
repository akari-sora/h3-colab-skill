# MCP 伺服器（`h3mac.sh mcp`）

[English](en/mcp.md)　｜　[本機介面](ui.md)

讓 Claude Code、Codex 或任何支援 MCP 的 AI 代理，直接在這台 Apple Silicon Mac 上用 MiniMax H3 生成圖片、影片和配音：
查這台會做什麼、先估時間、排隊生成、等結果、取消。走 stdio，只用 Python 標準函式庫，不開任何網路埠。

代理送的工作和[本機介面](ui.md)是**同一個佇列與紀錄**：介面上看得到代理送的工作（標著「agent 送的」），
可以在介面上播放、取消或重跑；代理也查得到介面送的工作。

先照 [Mac 安裝](../localguide.md#mac-mlx) 跑過一次 `setup`。下面的 `<skill>` 換成 skill 實際的完整路徑，
例如 `/Users/you/.claude/skills/h3-multimodal-colab`（MCP 設定不展開 `~`，要寫完整路徑）。

## 加到 Claude Code

```sh
claude mcp add --transport stdio --scope user h3mac -- sh <skill>/scripts/h3mac.sh mcp
```

或寫在專案的 `.mcp.json`：

```json
{
  "mcpServers": {
    "h3mac": {
      "command": "sh",
      "args": ["<skill>/scripts/h3mac.sh", "mcp"]
    }
  }
}
```

`claude mcp list` 看得到 `h3mac` 就好了。第一次啟動若這台還沒有 uv，`h3mac.sh` 會先下載它（幾秒到幾十秒）；
逾時可以先在終端機跑一次 `sh <skill>/scripts/h3mac.sh caps`，或設 `MCP_TIMEOUT=60000` 再開 Claude Code。

## 加到 Codex

```sh
codex mcp add h3mac -- sh <skill>/scripts/h3mac.sh mcp
```

或寫在 `~/.codex/config.toml`：

```toml
[mcp_servers.h3mac]
command = "sh"
args = ["<skill>/scripts/h3mac.sh", "mcp"]
startup_timeout_sec = 60   # 第一次可能要先下載 uv
tool_timeout_sec = 120     # status 每次最多等 50 秒，低於這個值
```

## 模型放在別的地方

預設用 `~/h3`。模型和引擎裝在別處時，設 `H3MAC_HOME`：

```sh
claude mcp add --transport stdio --scope user --env H3MAC_HOME=/Volumes/Work/h3 h3mac -- sh <skill>/scripts/h3mac.sh mcp
```

```toml
[mcp_servers.h3mac.env]
H3MAC_HOME = "/Volumes/Work/h3"
```

本機介面要用同一個 `H3MAC_HOME` 開，才會看到同一個佇列。

## 工具

| 工具 | 做什麼 | 會改東西嗎 |
|---|---|---|
| `caps` | 這台會做哪些類型和影片模式，裝了哪些模型組（`models`；job 裡寫 `model` 選用）（只看檔案，不到一秒） | 否 |
| `check` | 引擎、模型、ffmpeg、可用記憶體與硬碟；`ok=false` 時列出 setup 要補什麼 | 否 |
| `plan` | 每個 job 的畫面大小、格數、步數、是不是 `quick`、畫面另外用的提示詞（`picture_prompt`）、預估時間、警告、這台做不了的原因，以及要不要使用者確認。不生成 | 否 |
| `run` | 排進佇列，立刻回 `job_id`（24 GB 的 Mac 上，480P、5 秒的 preview 要 2–15 分鐘，長的 720P 或 `quality` 可到約三小時；估計看 `plan`） | 是 |
| `status` | 一個工作的狀態與進度；`wait_seconds`（最多 50）會等到它結束；不給 `job_id` 列最新 20 個 | 否 |
| `cancel` | 取消排隊中或正在跑的工作，引擎和它開的程式一起停 | 是 |
| `results` | 工作的 `results.json` 和每個成品檔的完整路徑 | 否 |

`plan` 和 `run` 收 `manifest`（manifest.json 的完整路徑，裡面的檔案路徑相對於它）或 `jobs`（直接給 job 清單，
檔案路徑要完整），格式和 skill 的 [manifest.md](../h3-multimodal-colab/references/manifest.md) 相同；
`profile` 是 `preview`（預設）或 `quality`。素材在 `run` 時就複製進工作資料夾，原檔之後刪掉也能重跑。

## 流程

```text
caps → plan（把摘要給使用者看）→ run → status(wait_seconds=50)…直到 final → results
```

`run` 有三道關卡，沒過會回 `isError` 和該怎麼做，代理照著問使用者，使用者同意後再呼叫一次：

| 參數 | 什麼時候要 | 代理該做的 |
|---|---|---|
| `accept_license=true` | 這台第一次生成（還沒同意過 MiniMax H3 授權） | 把錯誤訊息裡的授權重點和全文連結給使用者看，使用者同意才帶 |
| `voice_consent=true` | 有參考聲音、參考生成裡的聲音檔、帶聲音的參考影片或要延伸的影片、drive_audio 錄音 | 問使用者這些聲音是不是本人的、或已取得本人同意（使用政策第 13 條） |
| `confirmed=true` | 一次兩支以上影片 | 先 `plan`，把尺寸、秒數、預估時間給使用者看，同意後才帶 |

授權同意紀錄（`~/.config/minimax-h3-mlx/license-accepted.json`）和 `setup`、本機介面、引擎共用：在任一處同意過就不會再擋。

一次只跑一個工作；同時有好幾個代理或介面送工作時，照順序排隊。代理關掉後，排好的工作會由還開著的介面或下一個
MCP 伺服器接手。

## 自己測試

用 [MCP Inspector](https://github.com/modelcontextprotocol/inspector) 的命令列模式：

```sh
npx @modelcontextprotocol/inspector --cli sh <skill>/scripts/h3mac.sh mcp --method tools/list
npx @modelcontextprotocol/inspector --cli sh <skill>/scripts/h3mac.sh mcp --method tools/call --tool-name caps
```

## 協定

- stdio、一行一個 JSON-RPC 訊息；stdout 只放協定訊息，其他輸出都在 stderr。
- 支援 2026-07-28（每個要求帶 `_meta` 的版本、`server/discover`）和舊的 `initialize` 握手
  （2025-11-25、2025-06-18、2025-03-26、2024-11-05）。不支援的版本回錯誤 -32022 並列出支援的版本。
- 工具結果同時有文字（JSON）和 `structuredContent`。
