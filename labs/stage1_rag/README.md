# 階段 1：RAG（Lecture 3）

筆記：[Lecture3.md](../../notes/Lecture3.md) · [RAG-實作入門.md](../../notes/RAG-實作入門.md)

> 1-1、1-2、1-3 都已有骨架。

## 1-1 手寫 BM25

檔案：[`bm25.py`](bm25.py)（5 個 TODO）、資料：[`data/docs.jsonl`](data/docs.jsonl)（虛構筆記 App 的 30 篇說明文件）、[`data/queries.jsonl`](data/queries.jsonl)（20 個 query）

```bash
uv run pytest stage1_rag                          # 照順序做到綠燈：tokenize → idf → term_score → recall_at_k → reciprocal_rank
uv run python -m stage1_rag.bm25                  # 20 個 query 的 Recall@5、MRR
uv run python -m stage1_rag.bm25 --compare        # 和 rank_bm25 套件對照
```

- **做什麼**：不用套件，自己寫 tokenize、IDF、TF 飽和函數，再和 `rank_bm25` 對照。
- **驗收**：20 個 query 的 Recall@5、MRR 記到 [實驗日誌](../README.md#實驗日誌)。對應 HW1 `test_bm25.py`。
- **不用呼叫模型**：完全離線，不花錢也不占免費額度。

**query 分兩類**：14 個 `keyword`（和答案共用關鍵字，含錯誤代碼 E-1042、E-3307）、6 個 `paraphrase`（換句話說，例如「get my money back」對應退款文件）。分開看兩類的分數，就知道 BM25 擅長什麼、漏掉什麼。這也是 1-2 要加 embedding 的理由。

**完成後想一想**
- `paraphrase` 類的分數為什麼低？哪一題是「運氣好」剛好共用一個字才找到的？
- 「dark mode」為什麼第 1 名不是 Appearance 那篇？如果文件裡寫的是 dark mode 而不是 dark appearance 呢？
- 你的分數和 `rank_bm25` 不一樣，但排名一樣。差在 IDF 公式的哪裡？什麼情況下排名也會不一樣？（提示：一個詞出現在超過一半的文件時）
- 把 `k1` 改成 0 或 `b` 改成 0，排名會怎麼變？

## 1-2 混合檢索 + RRF

檔案：[`hybrid.py`](hybrid.py)（4 個 TODO），資料和 1-1 相同。

```bash
uv run pytest stage1_rag/test_hybrid.py                          # 照順序做到綠燈：cosine_similarity → DenseIndex.search → rrf_fuse → hybrid_search
uv run --system-certs python -m stage1_rag.hybrid                # 20 個 query × 三種檢索器的 Recall@5、MRR
uv run --system-certs python -m stage1_rag.hybrid --query "dark mode"   # 單一 query 在三種檢索器的前 5 名
```

- **做什麼**：BM25 + embedding 檢索，再用 Reciprocal Rank Fusion（RRF）合併兩份排名。
- **embedding**：透過 OpenRouter 呼叫免費的 `nvidia/nemotron-3.5-embed-1b:free`（同一把 key，$0）。向量快取在 `.lm_cache/embeddings/`，同一段文字只送一次；用量記在同一本帳。測試用假的 embedding，不連網路。
- **驗收**：三種檢索器的分數記到[實驗日誌](../README.md#實驗日誌)，分 keyword、paraphrase 兩類來看，再回答下面的問題。
- **不要預設混合一定最好**：混合有沒有贏、贏在哪、輸在哪，就是這個練習要找的答案。如果某一題混合後反而掉出前 5 名，用 `--query` 看兩邊的排名，找出原因。

**完成後想一想**
- embedding 在 paraphrase 類表現如何？跟 1-1 想一想的第 1 題對照。
  - **答**：paraphrase 的 R@5 從 0.17（BM25）升到 1.00，MRR 從 0.17 升到 0.92。BM25 要靠字面重疊，embedding 比的是語意，所以換了說法也找得到。這和 1-1 的觀察一致。
- 混合有沒有比單一檢索器好？如果沒有，是哪一題被拉下來？兩份排名各說了什麼？
  - **答**：沒有。hybrid 的 R@5 是 0.95，dense 是 1.00，差別只在 q17「too many phones and laptops on one account」。dense 把正解 d24 排第 1，但 d24 和 query 一個字都沒對上，BM25 根本沒列出它，所以 d24 只拿到一票（1/61）。BM25 靠「account」把 d26（Delete your account）、d01 排在前面，這兩篇在兩份排名都有分數，融合後超過 d24，d24 掉到第 6。
- RRF 讓兩個檢索器的票數一樣重。什麼樣的資料或 query，BM25 那一票特別值得？什麼時候它只是在扯後腿？
  - **值得**：錯誤碼、產品代號、版本號、函式名稱這類 embedding 沒看過，或使用者要的就是那個確切字的情況。但這份資料沒有證明這點，因為 E-1042、E-3307 dense 也找得到。
  - **扯後腿**：BM25「部分對上但找錯」的時候，例如常見詞、字相同但語境不同（q17 的 account）。q15 也有同樣的問題：d19 靠「roll back」的 back 在 BM25 排第 2、dense 排第 7，混合後衝到第 1，正解 d11 從第 1 掉到第 3。它還在前 5 名所以 R@5 看不出來，但 MRR 掉了，這也是 hybrid paraphrase MRR（0.72）比 dense（0.92）低很多的原因。
- 這份資料只有 30 篇很短、很乾淨的文件。換成上千篇、充滿產品代號和專有名詞的文件，你預期結果會怎麼變？
  - **答（預期，尚未驗證）**：dense 會退步，因為語意相近的文件變多，正解比較難擠進前 5，代號也容易被當成雜訊。BM25 會比較有價值，因為少見的代號 IDF 很高，可以一擊命中。hybrid 比較有機會贏過兩個單一檢索器，前提可能是要調整權重或 RRF 的 k 值。

**延伸（選做）**：原本規劃的「比較切塊大小、情境化切塊」在這份資料上做不出差別（每篇文件只有一兩句，沒有東西可以切）。等之後換成長文件時再做。

## 1-3 Agentic RAG

檔案：[`agentic.py`](agentic.py)（3 個 TODO）、資料：[`data/multihop.jsonl`](data/multihop.jsonl)（8 題多跳問題），文件和 1-1 相同。

```bash
uv run pytest stage1_rag/test_agentic.py                                   # 照順序做到綠燈：parse_action → run_agent → check_citations
LABS_EVAL_IDS=m01,m07 uv run --system-certs python -m stage1_rag.agentic   # 先試 2 題（橋接、並列各一）
uv run --system-certs python -m stage1_rag.agentic                         # 全部 8 題：一次性 RAG vs agentic
uv run --system-certs python -m stage1_rag.agentic --show m01              # 看某一題 agent 每一步查了什麼
```

- **做什麼**：把檢索包成工具，讓模型自己決定查不查、查什麼、要不要再查。模型每一輪回 `SEARCH: ...` 或 `ANSWER: ... / SOURCES: ...`，程式負責執行檢索、把結果送回去。這就是最小的 agent loop，3-1 的 ReAct 會再擴充它。
- **對照組**：一次性 RAG（`one_shot_answer`，已完成），拿問題本身檢索一次、回答一次。
- **檢索預設用 BM25、k=3**：BM25 完全離線，不占免費次數。k 刻意設小，一次查不完才看得出多跳的差別。可以用 `--retriever dense` 換成 embedding（每次 SEARCH 多一次 embedding 呼叫）。
- **題目分兩型**：
  - 6 題 `bridge`（橋接）：題目只提到第一篇的內容，第二篇要讀完第一篇才知道該查什麼。例如 m01：E-3307 → d24 說要升級 Pro → 再查 d09 才知道 Pro 的價格。
  - 2 題 `parallel`（並列）：兩篇的關鍵字都在題目裡，一次檢索就找得到。這兩題是對照組。
  - 已用 BM25 離線確認：一次檢索在 bridge 題最多只找到 1 篇正解，parallel 題 2 篇都找得到。
- **輸出的欄位**：對＝答案命中關鍵字；證據＝正解文件被檢索到的比例；引用＝正解文件被引用的比例；編造＝引用了檢索結果裡沒有的文件。
- **驗收**：分 bridge、parallel 兩型，把兩種方法的準確率、證據召回、編造引用數和模型呼叫次數記到[實驗日誌](../README.md#實驗日誌)。
- **免費次數**：一次性 RAG 每題 1 次，agentic 每題最多 4 次，8 題最多 40 次，在每天 50 次的上限內。結果有快取，重跑不占次數；但改了 prompt 或 `parse_action` 讓對話內容不同，就會重新呼叫。

**完成後想一想**
- agentic 在 bridge 題贏了多少？在 parallel 題有沒有贏？多花的模型呼叫值不值得？
- 用 `--show` 看一題 agent 答錯的題目：是沒查到（證據＝0），還是查到了卻答錯？兩種錯要用不同的方法修。
- 有沒有「編造引用」？模型引用了沒看過的文件時，答案還能信嗎？如果要擋下來，程式應該怎麼做？
- 步數用完還沒回答（answer＝None）的題目，是在原地打轉（重複同一個 query）還是方向錯了？如果最後一步強迫它回答，結果會更好還是只是猜？
- 這裡的評分只看關鍵字。舉一個「關鍵字命中但答案其實錯」的例子（7-2 會改用 LLM judge）。
