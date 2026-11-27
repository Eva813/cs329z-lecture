"""練習 1-1：手寫 BM25（對應 Lecture 3）。

不用任何套件，自己寫出 BM25 關鍵字檢索，再和 `rank_bm25` 套件的結果對照。
資料是虛構筆記 App「Quillnote」的 30 篇說明文件，加上 20 個標好答案的 query。

步驟
  1. 依序實作標了 TODO 的五個函式：
       tokenize → BM25.idf → BM25.term_score → recall_at_k → reciprocal_rank
     每做完一個就跑一次測試（不花錢、不用網路）：
       uv run pytest stage1_rag
  2. 測試全綠後，跑 20 個 query，看 Recall@5 和 MRR：
       uv run python -m stage1_rag.bm25
  3. 和 rank_bm25 套件對照（要先 `uv add rank-bm25`）：
       uv run python -m stage1_rag.bm25 --compare
  4. 把結果記到 labs/README.md 的實驗日誌。

BM25 公式（Lucene 版本，k1=1.5、b=0.75）：

    score(q, d) = Σ_{t ∈ q} IDF(t) × tf × (k1 + 1) / (tf + k1 × (1 − b + b × |d| / avgdl))

    IDF(t) = ln(1 + (N − df + 0.5) / (df + 0.5))

  N：文件總數；df：含有詞 t 的文件數；tf：詞 t 在文件 d 出現的次數；
  |d|：文件 d 的詞數；avgdl：所有文件的平均詞數。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

# 停用詞：太常見、幾乎每篇都有，對排序沒有幫助的字。tokenize 要把它們拿掉。
STOPWORDS = frozenset(
    """
    a an and are as at be by can do does for from how i in is it its me my
    of on or the this that to was what when with you your
    """.split()
)

# 詞 = 英數字串；連字號只有夾在英數字中間才保留（"e-1042"、"two-factor"）。
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


# ---- 斷詞（TODO）-----------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """TODO：把一段英文切成詞的 list。

    規則：
      1. 全部轉小寫。
      2. 詞由英文字母和數字組成；詞中間的連字號要保留，讓錯誤代碼和複合詞維持一個詞：
         "E-1042" → "e-1042"、"two-factor" → "two-factor"。
         其他符號都當作分隔：  "Ctrl+K" → ["ctrl", "k"]、"Settings > Account" → ["settings", "account"]。
      3. 去掉 STOPWORDS 裡的詞。
      4. 不做詞幹還原（stemming）："devices" 和 "device" 是不同的詞。

    例：tokenize("How do I fix Error E-1042?") == ["fix", "error", "e-1042"]

    提示：re.findall 配一個正規表達式就能完成第 2 步。
    """
    tokens = _TOKEN_PATTERN.findall(text.lower())
    return [t for t in tokens if t not in STOPWORDS]


# ---- BM25（idf、term_score 是 TODO）----------------------------------------

class BM25:
    """BM25 索引。建立時先把要用的統計數字算好，查詢時只做加總。"""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        """
        Args:
            corpus: 已經斷好詞的文件，每篇是一個詞的 list。
            k1: TF 飽和程度。越大，詞重複出現帶來的加分越多；0 表示只看「有沒有出現」。
            b: 長度正規化程度。1 表示完全依文件長度調整；0 表示不管長度。
        """
        if not corpus:
            raise ValueError("corpus 不能是空的")
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus)
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / self.n_docs
        # tf[i][t]：詞 t 在第 i 篇出現幾次
        self.tf = [Counter(doc) for doc in corpus]
        # df[t]：有幾篇文件含有詞 t（同一篇出現多次只算一次）
        self.df = Counter(t for doc in corpus for t in set(doc))

    def idf(self, term: str) -> float:
        """TODO：回傳詞 term 的 IDF（逆文件頻率）。

        公式：ln(1 + (N − df + 0.5) / (df + 0.5))，N 是 self.n_docs，df 是 self.df[term]。
        越少文件含有這個詞，IDF 越高；沒出現過的詞 df 是 0，IDF 最高。
        前面的「1 +」保證結果永遠大於 0（rank_bm25 沒有這個「1 +」，對照時會看到差別）。
        """
        # self.df 是 Counter，沒出現過的詞會回傳 0，不會 KeyError。
        df = self.df[term]
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def term_score(self, term: str, doc_idx: int) -> float:
        """TODO：回傳詞 term 對第 doc_idx 篇文件的分數。

        公式：IDF × tf × (k1 + 1) / (tf + k1 × (1 − b + b × |d| / avgdl))
        詞沒出現在這篇（tf == 0）時回傳 0.0。

        這個分數的兩個特性（測試會檢查）：
          - TF 飽和：tf 越大分數越高，但永遠不會超過 IDF × (k1 + 1)。
          - 長度正規化：同樣的 tf，文件越長分數越低（b = 0 時不受長度影響）。
        """
        tf = self.tf[doc_idx][term]
        if tf == 0:
            return 0.0
        idf = self.idf(term)
        doc_len = self.doc_len[doc_idx]
        # 文件比平均長時 > 1，分數被壓低；b = 0 時恆為 1，不看長度。
        length_norm = 1 - self.b + self.b * doc_len / self.avgdl
        return idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)

    def score(self, query: list[str], doc_idx: int) -> float:
        """query 裡每個詞的 term_score 加總。query 裡重複的詞會重複計分。"""
        return sum(self.term_score(t, doc_idx) for t in query)

    def search(self, query: list[str], k: int = 5) -> list[tuple[int, float]]:
        """回傳分數最高的 k 篇，格式是 [(doc_idx, score), ...]，分數由高到低。

        分數相同時，doc_idx 小的排前面；分數是 0 的文件不回傳。
        """
        scored = [(i, self.score(query, i)) for i in range(self.n_docs)]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]


# ---- 評估指標（TODO）-------------------------------------------------------

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """TODO：前 k 名裡找回了幾成的正確文件。

    公式：|retrieved 前 k 個 ∩ relevant| / |relevant|
    例：recall_at_k(["d3", "d1", "d2"], {"d1", "d9"}, k=2) == 0.5

    Raises:
        ValueError: relevant 是空的（無法計算）。
    """
    if not relevant:
        raise ValueError("relevant 是空的（無法計算）")
    hits = set(retrieved[:k]) & relevant
    return len(hits) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """TODO：第一個正確文件排第幾名，取倒數；一個都沒找到就是 0.0。

    例：reciprocal_rank(["d5", "d3", "d1"], {"d1"}) == 1 / 3
    所有 query 的 reciprocal_rank 取平均，就是 MRR（Mean Reciprocal Rank）。
    """
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


# ---- 執行評估（已完成）------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_data() -> tuple[list[dict], list[dict]]:
    """回傳 (docs, queries)。每篇文件用標題加內文來檢索。"""
    return load_jsonl(DATA_DIR / "docs.jsonl"), load_jsonl(DATA_DIR / "queries.jsonl")


def doc_tokens(doc: dict) -> list[str]:
    return tokenize(f"{doc['title']} {doc['text']}")


def evaluate(k: int = 5) -> None:
    docs, queries = load_data()
    ids = [d["id"] for d in docs]
    index = BM25([doc_tokens(d) for d in docs])

    print(f"{'id':4} {'kind':10} {'R@' + str(k):>5} {'RR':>5}  前 {k} 名          query")
    by_kind: dict[str, list[tuple[float, float]]] = {}
    for q in queries:
        hits = [ids[i] for i, _ in index.search(tokenize(q["query"]), k)]
        relevant = set(q["relevant"])
        r, rr = recall_at_k(hits, relevant, k), reciprocal_rank(hits, relevant)
        by_kind.setdefault(q["kind"], []).append((r, rr))
        marked = " ".join(f"[{h}]" if h in relevant else h for h in hits) or "（沒有結果）"
        print(f"{q['id']:4} {q['kind']:10} {r:5.2f} {rr:5.2f}  {marked:18} {q['query']}")

    print()
    everything = [pair for pairs in by_kind.values() for pair in pairs]
    for name, pairs in [*sorted(by_kind.items()), ("全部", everything)]:
        recall = sum(r for r, _ in pairs) / len(pairs)
        mrr = sum(rr for _, rr in pairs) / len(pairs)
        print(f"{name:10} n={len(pairs):2}  Recall@{k}={recall:.2f}  MRR={mrr:.2f}")
    print("\n[dXX] 是正確答案。")


def compare_with_rank_bm25(k: int = 5) -> None:
    """用同樣的斷詞，比較自己的 BM25 和 rank_bm25.BM25Okapi 的前 k 名。"""
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        raise SystemExit("請先安裝：uv add rank-bm25") from None

    docs, queries = load_data()
    ids = [d["id"] for d in docs]
    corpus = [doc_tokens(d) for d in docs]
    mine, theirs = BM25(corpus), BM25Okapi(corpus, k1=1.5, b=0.75)

    same_top1 = same_topk = 0
    for q in queries:
        tokens = tokenize(q["query"])
        a = [ids[i] for i, _ in mine.search(tokens, k)]
        scores = theirs.get_scores(tokens)
        order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
        b = [ids[i] for i in order if scores[i] > 0][:k]
        same_top1 += bool(a[:1] == b[:1])
        same_topk += a == b
        if a != b:
            print(f"{q['id']} {q['query']}\n  自己的：  {a}\n  rank_bm25：{b}")
        if a and b:
            top = mine.search(tokens, 1)[0]
            print(f"{q['id']} 第 1 名分數　自己的 {ids[top[0]]}={top[1]:.3f}"
                  f"　rank_bm25 {b[0]}={scores[ids.index(b[0])]:.3f}")
    n = len(queries)
    print(f"\n第 1 名相同：{same_top1}/{n}　前 {k} 名完全相同：{same_topk}/{n}")


def main() -> None:
    parser = argparse.ArgumentParser(description="練習 1-1：手寫 BM25")
    parser.add_argument("--compare", action="store_true", help="和 rank_bm25 套件對照")
    parser.add_argument("-k", type=int, default=5, help="取前幾名（預設 5）")
    args = parser.parse_args()
    compare_with_rank_bm25(args.k) if args.compare else evaluate(args.k)


if __name__ == "__main__":
    main()
