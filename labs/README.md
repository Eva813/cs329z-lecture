# CS329Z 實作練習

照課程脈絡分 8 個階段加一個總整專案。每個練習都有**測資和分數**，各階段共用 `common/`，最後組成一個完整的 agent。

## 第一次設定

```bash
cd labs
cp .env.example .env          # 填入 OPENROUTER_API_KEY（和 HW1 同一把即可）
uv sync                       # 建立 labs/.venv（Python 3.11+，uv 會自動下載）
uv run pytest                 # 跑全部不花錢的測試
```

所有指令都在 `labs/` 底下用 `uv run` 執行。需要新套件時用 `uv add <套件>`。

> **在公司網路出現 `invalid peer certificate: UnknownIssuer`？** 公司的 TLS 代理會擋下 uv 的連線。在指令加上 `--system-certs`（例如 `uv sync --system-certs`），或在 `~/.zshrc` 加一行 `export UV_SYSTEM_CERTS=1`，之後就不用每次都加。

## 每個練習的流程

1. **讀**：看該階段 README 連到的筆記 `../notes/LectureX.md`
2. **紅燈**：`uv run pytest <路徑>`，確認測試失敗
3. **實作**：填 `TODO`
4. **綠燈**：測試全過（不花錢，用假模型）
5. **實測**：`LABS_EVAL_SLICE=5` 先跑 5 筆，再跑全部
6. **記錄**：結果寫進下面的實驗日誌

## 不能推上 GitHub 的東西

這個 repo 是 **public fork**，推上去的東西都是公開的。根目錄的 `.gitignore` 已排除以下項目：

- `.env`：API key
- `.lm_cache/`、`runs/`：快取、帳本、執行記錄
- `labs/hw/`：HW1/HW2 解答只放本機（課程要求作業 repo 保持 private）

commit 前可以先跑 `git status` 確認一次。

## 進度

| 階段 | 練習 | 對應講次 | 狀態 |
|---|---|---|---|
| 0 基本功 | 0-1 LM 包裝層（快取／記帳／預算） | L1–2 | ⬜ |
| | 0-2 上下文工程對照實驗 | L2 | ⬜ |
| 1 RAG | 1-1 手寫 BM25 · 1-2 混合檢索 + RRF · 1-3 Agentic RAG | L3 | ⬜ |
| 2 工具 | 2-1 工具註冊表 + Schema 驗證 · 2-2 自製 MCP server | L4 | ⬜ |
| 3 Agent loop ⭐ | 3-1 手寫 ReAct · 3-2 DSPy vs LangGraph · 3-3 Workflow 模式 · 3-4 上下文壓縮 | L5–6 | ⬜ |
| 4 記憶 | 4-1 MemGPT 風格 · 4-2 Mem0 風格 | L7 | ⬜ |
| 5 多 agent／優化 | 5-1 單 vs 多 agent · 5-2 Best-of-N · 5-3 Prompt 優化 | L8–9 | ⬜ |
| 6 資料 | 6-1 合成任務 · 6-2 品質篩選 · 6-3 資料飛輪 | L10–12 | ⬜ |
| 7 評測 ⭐ | 7-1 Harbor 任務 · 7-2 LLM judge 校準 · 7-3 模擬使用者 | L13、15 | ⬜ |
| 8 安全 | 8-1 Prompt injection 紅隊 · 8-2 Guardrails | L17 | ⬜ |
| 總整 | 個人信箱助理 agent | 全部 | ⬜ |

時間有限時，優先做這五個：**3-1、1-2、2-1、7-1、7-2**。

## 實驗日誌

一次只改一個變因。每次實驗記一行：

| 日期 | 練習 | 改了什麼 | 分數 | 花費 | 觀察 |
|---|---|---|---|---|---|
| | | | | | |

## 目錄

```
labs/
├── common/            共用：LM 包裝層（之後再加軌跡記錄等）
├── tests/             common/ 的測試
├── stage0_basics/ … stage8_safety/
├── capstone/
└── hw/                HW1/HW2 解壓到這裡（不進 git）
```
