# 階段 1：RAG（Lecture 3）

筆記：[Lecture3.md](../../notes/Lecture3.md) · [RAG-實作入門.md](../../notes/RAG-實作入門.md)

> 1-1 已有骨架；1-2、1-3 尚未建立，開始時請 Claude 依照階段 0 的格式建立。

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

- **做什麼**：BM25 + embedding + Reciprocal Rank Fusion。比較三種切塊大小，以及加不加情境化切塊。
- **驗收**：同一組 query 下，混合檢索的 Recall@5 要高於任一單一檢索器。

## 1-3 Agentic RAG

- **做什麼**：把檢索包成工具，讓模型自己決定查不查、查什麼、要不要再查。
- **驗收**：多跳問題的準確率和一次性 RAG 比較；檢查引用是否真的出自檢索結果。
