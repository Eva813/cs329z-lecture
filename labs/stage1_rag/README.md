# 階段 1：RAG（Lecture 3）

筆記：[Lecture3.md](../../notes/Lecture3.md) · [RAG-實作入門.md](../../notes/RAG-實作入門.md)

> 尚未建立骨架。開始這個階段時，請 Claude 依照階段 0 的格式建立程式骨架與測試。

## 1-1 手寫 BM25

- **做什麼**：不用套件，自己寫 tokenize、IDF、TF 飽和函數，再和 `rank_bm25` 對照。
- **驗收**：自訂 20 個 query，計算 Recall@5、MRR。對應 HW1 `test_bm25.py`。

## 1-2 混合檢索 + RRF

- **做什麼**：BM25 + embedding + Reciprocal Rank Fusion。比較三種切塊大小，以及加不加情境化切塊。
- **驗收**：同一組 query 下，混合檢索的 Recall@5 要高於任一單一檢索器。

## 1-3 Agentic RAG

- **做什麼**：把檢索包成工具，讓模型自己決定查不查、查什麼、要不要再查。
- **驗收**：多跳問題的準確率和一次性 RAG 比較；檢查引用是否真的出自檢索結果。
