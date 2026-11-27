# 階段 1：RAG（Lecture 3）

筆記：[Lecture3.md](../../notes/Lecture3.md) · [RAG-實作入門.md](../../notes/RAG-實作入門.md)

> 1-1、1-2 已有骨架；1-3 尚未建立，開始時請 Claude 依照同樣的格式建立。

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
  - **扯後腿**：BM25「部分對上但找錯」的時候，例如常見詞、字相同但語境不同（q17 的 account）。paraphrase 題裡 BM25 完全找不到的（q15、q16、q18、q20）反而沒有拖累結果，因為沒有錯的共識去干擾 dense。
- 這份資料只有 30 篇很短、很乾淨的文件。換成上千篇、充滿產品代號和專有名詞的文件，你預期結果會怎麼變？
  - **答（預期，尚未驗證）**：dense 會退步，因為語意相近的文件變多，正解比較難擠進前 5，代號也容易被當成雜訊。BM25 會比較有價值，因為少見的代號 IDF 很高，可以一擊命中。hybrid 比較有機會贏過兩個單一檢索器，前提可能是要調整權重或 RRF 的 k 值。

**延伸（選做）**：原本規劃的「比較切塊大小、情境化切塊」在這份資料上做不出差別（每篇文件只有一兩句，沒有東西可以切）。等之後換成長文件時再做。

## 1-3 Agentic RAG

- **做什麼**：把檢索包成工具，讓模型自己決定查不查、查什麼、要不要再查。
- **驗收**：多跳問題的準確率和一次性 RAG 比較；檢查引用是否真的出自檢索結果。
