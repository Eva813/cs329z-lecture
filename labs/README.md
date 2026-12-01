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

## 模型選擇與免費額度

預設模型是 **`nvidia/nemotron-3-ultra-550b-a55b:free`**（OpenRouter 免費版，0 元）。要換模型時，在 `.env` 加一行 `LABS_MODEL=<模型名稱>`。

| 模型 | 用途 |
|---|---|
| `nvidia/nemotron-3-ultra-550b-a55b:free` | **預設**。免費模型裡規模最大（550B，每次啟用 55B），context 1M，支援工具呼叫 |
| `google/gemma-4-31b-it:free` | 備選免費模型，但 Google 常過載（503／429） |
| `openai/gpt-6-luna` | HW1 的評分模型，付費但很便宜。做作業前、或覺得免費模型常出錯時再切過去 |

**預設模型的測試結果（2026-11-25）**：中文回答、遵守 system 指令、多輪對話記得前文、照 prompt 輸出可解析的 JSON 都正常；練習 0-2 的三題陷阱信（e05、e18、e25）全部分對；每次回應約 1–5 秒。

**注意：它會先做隱藏推理**，連只回一個單字也要用掉約 100–160 個輸出 token。`max_tokens` 設太小（例如 20）就只會推理、來不及寫答案，`common/lm.py` 這時會直接報錯提醒你。建議 `max_tokens` ≥ 500。另外它不支援 `response_format` 參數（API 層級的強制 JSON），要 JSON 就在 prompt 裡要求、再自己解析。

### 免費模型要注意的地方

依據 [OpenRouter 官方說明](https://openrouter.ai/docs/api-reference/limits)（2026-11-25 查閱）：

- **限流**：所有 `:free` 模型合計計算

  | 帳戶累計儲值 | 每分鐘 | 每天（UTC 日） |
  |---|---|---|
  | 未滿 10 credits | 20 次 | **50 次** |
  | 10 credits 以上 | 20 次 | 1000 次 |

  - 超過上限會收到 HTTP 429。`common/lm.py` 會自動重試幾次，但每日上限用完之後重試也沒用，只能等隔天（UTC 時間）。
  - 多開 key 或多開帳號不會提高上限。
  - 想查今天還剩幾次：`curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_API_KEY"`，看回傳的 `free_model_daily_requests` 欄位。
- **省次數的方法**：開發時先用 `LABS_EVAL_SLICE=5` 只跑少量；快取命中的呼叫不會打到 API，也不計次。改 prompt 會讓所有呼叫重新計次，改解析或計分函式則不會。
- **隱私**：OpenRouter 本身預設不記錄 prompt 和回覆，但請求最後由各模型的供應商處理，**兩個免費模型的供應商都會保留內容**：
  - **Nvidia**（預設模型）：OpenRouter 的[供應商頁面](https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free/providers)寫明「Your use is logged for security purposes and to improve NVIDIA products and services」，並要求「please do not upload any confidential information or personal data」。用於改善產品的紀錄不會連到你的身分。沒有寫保存期限，也沒有明說是否拿來訓練模型。條款：[NVIDIA API Trial Terms of Service](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf)、[NVIDIA Privacy Policy](https://www.nvidia.com/en-us/about-nvidia/privacy-policy/)。
  - **Google AI Studio**（Gemma）：OpenRouter 標示它會保留 prompt；綁自己的 Google key 時也一樣，因為免費 key 沒有零資料保留合約。

  結論：**只送虛構或公開的資料**。練習用的資料都是虛構的，沒有問題。
- **共用額度擠爆（429 `rate-limited upstream`）**：免費版 Gemma 是所有人共用 Google 的同一份額度，尖峰時段常被用光。解法是到 [OpenRouter BYOK](https://openrouter.ai/workspaces/default/byok) 綁自己的 Google AI Studio key（[免費申請](https://aistudio.google.com/apikey)），程式不用改。設定時 Fallback 選「Fall back to OpenRouter's Google AI Studio capacity」，ZDR 選「Use OpenRouter's default」。
- **花費永遠是 0**：`LABS_BUDGET_USD` 不會觸發，但帳本照樣記 token 數。
- **能力比付費模型弱**：同一個練習換模型後分數差很多是正常的，記在實驗日誌裡，這本身也是很好的觀察。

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
| 0 基本功 | 0-1 LM 包裝層（快取／記帳／預算） | L1–2 | ✅ |
| | 0-2 上下文工程對照實驗 | L2 | 進行中（30 封待跑） |
| 1 RAG | 1-1 手寫 BM25 · 1-2 混合檢索 + RRF · 1-3 Agentic RAG | L3 | ✅ |
| 2 工具 | 2-1 工具註冊表 + Schema 驗證 · 2-2 自製 MCP server | L4 | 2-1 ✅ |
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
| 2026-11-26 | 0-2（9 封小樣本，nemotron-3-ultra:free） | V1 只有指令（baseline） | acc 0.00，無法解析 9/9 | $0（免費） | 模型其實 9 封都答對，但回覆是 `**urgent**` 加一段理由，parse_label 認不得。沒指定輸出格式，程式就沒辦法用模型的回答 |
| 2026-11-26 | 0-2（9 封小樣本，nemotron-3-ultra:free） | V2 加 3 個 few-shot 範例 | acc 1.00 | $0（免費） | 範例的回答只有標籤，模型就照著只回一個字；陷阱信 e05、e10、e18 全對 |
| 2026-11-26 | 0-2（9 封小樣本，nemotron-3-ultra:free） | V3 類別定義＋只輸出 JSON | acc 1.00 | $0（免費） | 陷阱信全對；樣本太小，看不出定義對陷阱信有沒有額外幫助 |
| 2026-11-26 | 0-2（9 封小樣本，nemotron-3-ultra:free） | V4 類別定義＋先推理再回答 | acc 1.00 | $0（免費） | 陷阱信全對；和 V3 一樣，要等 30 封結果才能比較兩者差異 |
| 2026-11-27 | 1-1 手寫 BM25（20 個 query，k1=1.5、b=0.75） | baseline | 全部 Recall@5 0.75、MRR 0.72；keyword（14）Recall@5 1.00、MRR 0.96；paraphrase（6）Recall@5 0.17、MRR 0.17 | $0（離線） | keyword 幾乎全對，paraphrase 幾乎全錯（q20「wipe my profile and erase everything」完全沒結果）：詞對不上 BM25 就找不到，這是 1-2 要加 embedding 的理由 |
| 2026-11-27 | 1-1 手寫 BM25 | 和 rank_bm25 對照（`--compare`） | 第 1 名相同 20/20、前 5 名相同 20/20 | $0（離線） | 排名一樣，但自己的分數每題都略高（q01：9.432 vs 9.201），因為 Lucene 版 IDF 多了「1 +」 |
| 2026-11-27 | 1-2 混合檢索（20 個 query，nemotron-3.5-embed-1b:free，RRF k=60，各取 20 名候選） | 三種檢索器對照 | 全部 R@5／MRR：bm25 0.75／0.72、dense **1.00／0.95**、hybrid 0.95／0.89；paraphrase R@5：bm25 0.17、dense 1.00、hybrid 0.83；keyword 三者都是 1.00／0.96 | $0.00002（免費） | dense 把 paraphrase 全救回來，keyword 也全對；混合反而比 dense 差，只輸在 q17 |
| 2026-11-27 | 1-2 混合檢索 | 用 `--query` 查 q17「too many phones and laptops on one account」 | hybrid R@5 0.00（dense 1.00） | $0（快取） | 正解 d24 在 dense 排第 1，但 BM25 一個字都沒對上，沒有列出它，只拿到 1/61；BM25 靠「account」把 d26、d01 等錯的文件排前面，這些文件兩邊都加分，d24 掉到第 6。RRF 獎勵兩邊一致，但其中一邊錯了時，這種一致也是錯的。可以試：加權 RRF（dense 權重高）或調大 k |
| 2026-11-30 | 1-3 Agentic RAG（8 題多跳，nemotron-3-ultra:free，BM25，k=3，max_steps=4） | 一次性 RAG vs agentic | 準確率：bridge（6）one-shot **0.00** → agentic **1.00**；parallel（2）兩者都是 1.00。證據召回：one-shot 0.56、agentic 0.88。編造引用都是 0。模型呼叫：8 次 vs 18 次 | $0（免費） | bridge 題 agentic 全對，但 6 題只有 m01、m05 查了兩次；其他題第一次就寫出涵蓋兩篇的 query（m04「voice recording transcription pricing cost」），贏在改寫 query，不是多跳。m06 原句和文件用字不同，one-shot 證據 0，agentic 改寫成「sync conflict offline」兩篇都找到，和 1-2 的 paraphrase 問題相呼應。parallel 題 agentic 只是多花一倍呼叫 |
| 2026-11-30 | 1-3 Agentic RAG | 檢查題目設計 | m03、m05 證據 0.50 也答對 | $0（快取） | 出題漏洞：m03 光看 d24 就能答，m05 模型自己假設圖片會變成附件，第二篇都不是非用不可。真正需要兩篇的 bridge 題約 4 題；one-shot 全錯也有一部分是因為題目刻意挑了 BM25 會漏掉的，不能直接推論實際使用時 agentic 都會贏這麼多 |
| 2026-12-01 | 2-1 工具註冊表（離線，不呼叫模型） | 完成 5 個 TODO，跑 `pytest stage2_tools` | 43/43 通過 | $0（離線） | 最容易漏的是 bool 陷阱：`isinstance(True, int)` 是 True，`_json_type_name` 要先判斷 bool，`Literal` 也要用 `type() is` 比對，`Literal[1, True]` 才會被當成混用型別擋下來 |
| 2026-12-01 | 2-1 工具註冊表 | 跑示範：7 個寫死的呼叫（傳錯 → 修正） | 錯誤 4 次、成功 3 次，程式都沒有當掉 | $0（離線） | 參數錯誤的訊息很具體：`k: expected integer, got string`、`currency: must be one of 'USD', 'EUR', 'TWD', got 'JPY'`，模型照著改就好；不存在的工具會列出可用的工具。最弱的是 `get_doc("d99")` 只回 `KeyError: 'd99'`，模型看不出要先用 search_docs 查 id。應該改工具本身，回傳「找不到 d99，請先用 search_docs 查文件 id」 |

## 目錄

```
labs/
├── common/            共用：LM 包裝層（之後再加軌跡記錄等）
├── tests/             common/ 的測試
├── stage0_basics/ … stage8_safety/
├── capstone/
└── hw/                HW1/HW2 解壓到這裡（不進 git）
```
