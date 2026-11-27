"""練習 1-2：混合檢索 + RRF（對應 Lecture 3）。

1-1 看到 BM25 在 paraphrase 類幾乎全錯：query 和文件用字不同，BM25 就找不到。
這個練習加上 embedding 檢索（比的是意思，不是字面），再用 RRF 把兩份排名合併。

步驟
  1. 依序實作標了 TODO 的四個函式：
       cosine_similarity → DenseIndex.search → rrf_fuse → Retrievers.hybrid_search
     每做完一個就跑一次測試（用假的 embedding，不花錢、不用網路）：
       uv run pytest stage1_rag/test_hybrid.py
  2. 測試全綠後，比較 BM25、embedding、混合三種檢索（會呼叫 embedding API）：
       uv run --system-certs python -m stage1_rag.hybrid
     第一次會把 50 段文字送去轉向量（免費模型，$0），之後都讀快取，不再打 API。
  3. 把結果記到 labs/README.md 的實驗日誌。

RRF（Reciprocal Rank Fusion）公式：

    RRF(d) = Σ_{每一份排名 r} 1 / (k + rank_r(d))

  rank_r(d)：文件 d 在排名 r 裡是第幾名（從 1 開始）；d 不在 r 裡就不加分。
  k：常數，通常是 60。k 越大，第 1 名和第 10 名的差距越小。
  RRF 只看名次、不看分數，所以 BM25 分數（0～十幾）和 cosine（-1～1）不用先換算到同一個尺度。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math  # noqa: F401  cosine_similarity 會用到 math.sqrt
import os
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from common.lm import LABS_ROOT, LM, Usage, _openrouter_client
from stage1_rag.bm25 import BM25, doc_tokens, load_data, recall_at_k, reciprocal_rank, tokenize

Vector = list[float]

# 免費 embedding 模型（2048 維），透過 OpenRouter 呼叫（同一把 OPENROUTER_API_KEY）。
# 和預設的聊天模型一樣是 Nvidia 免費版：$0，但有請求次數上限，Nvidia 會記錄使用內容。
# 可以在 .env 設 LABS_EMBED_MODEL 換別的模型，例如付費的 "openai/text-embedding-3-small"
# （帳號要先儲值，每百萬 token $0.02）。換模型後快取 key 不同，會重新轉向量。
DEFAULT_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
RRF_K = 60


# ---- 向量相似度（TODO）-----------------------------------------------------

def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """TODO：回傳兩個向量的 cosine 相似度。

    公式：(a · b) / (|a| × |b|)
      a · b：對應位置相乘再加總；|a|：a · a 開根號。
    結果介於 -1 和 1：方向相同是 1，垂直（沒有共同成分）是 0，相反是 -1。
    只看方向、不看長度：把 a 乘上 3 倍，相似度不變。

    例：cosine_similarity([1, 0], [1, 1]) == 1 / √2 ≈ 0.707

    Raises:
        ValueError: 兩個向量長度不同，或其中一個是零向量（沒有方向，無法計算）。

    提示：不用 numpy，用 zip、sum、math.sqrt 就夠了。
    """
    if len(a) != len(b):
        raise ValueError("向量長度不同")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        raise ValueError("零向量無法計算 cosine 相似度")
    return dot / (norm_a * norm_b)


# ---- embedding 檢索（search 是 TODO）---------------------------------------

class DenseIndex:
    """embedding 檢索的索引：存好每篇文件的向量，查詢時和 query 向量逐一比較。"""

    def __init__(self, doc_vectors: list[Vector]) -> None:
        if not doc_vectors:
            raise ValueError("doc_vectors 不能是空的")
        self.doc_vectors = doc_vectors

    def search(self, query_vec: Vector, k: int = 5) -> list[tuple[int, float]]:
        """TODO：回傳和 query_vec 最相近的 k 篇，格式是 [(doc_idx, cosine), ...]，由高到低。

        相似度相同時，doc_idx 小的排前面。
        和 BM25.search 不同：相似度是 0 或負數的文件也要回傳。
        （embedding 幾乎不會剛好是 0；BM25 的 0 分代表「一個字都沒對上」，embedding 沒有這種情況。）

        提示：寫法可以參考 bm25.py 的 BM25.search。
        """
        scored = [
            (i, cosine_similarity(query_vec, vec))
            for i, vec in enumerate(self.doc_vectors)
        ]
        # 先比分數（負號讓高分在前），同分再比 doc_idx（小的在前）
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]


# ---- RRF（TODO）------------------------------------------------------------

def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """TODO：用 RRF 合併多份排名，回傳 [(doc_id, rrf_score), ...]，分數由高到低。

    每份排名是 doc_id 的 list，第 0 個是第 1 名。
    某篇文件出現在幾份排名裡，就加幾次 1 / (k + 名次)；沒出現的排名不加分。
    分數相同時，doc_id 字串小的排前面（"d03" 在 "d10" 前面）。

    例（k=60）：rrf_fuse([["d1", "d2"], ["d2", "d3"]])
      d2 = 1/62 + 1/61 ≈ 0.0325（兩份都有）
      d1 = 1/61        ≈ 0.0164
      d3 = 1/62        ≈ 0.0161
      → [("d2", 0.0325...), ("d1", 0.0164...), ("d3", 0.0161...)]

    想一想：這和 1-1 寫的 reciprocal_rank 有什麼關係？為什麼要加上 k，而不是直接用 1 / 名次？
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        # 名次從 1 開始，和公式的 rank_r(d) 一致
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + rank)
    # 先比分數（負號讓高分在前），同分再比 doc_id 字串（小的在前）
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


# ---- 三種檢索器（hybrid_search 是 TODO）-------------------------------------

def doc_text(doc: dict) -> str:
    """送去轉向量的文字：和 BM25 一樣用標題加內文。"""
    return f"{doc['title']}\n{doc['text']}"

"""
EmbedFn 代表一種函式：接收一個 list[str]，回傳 list[Vector]。」

Vector 也是別名，定義在檔案上方：Vector = list[float]
"""
EmbedFn = Callable[[list[str]], list[Vector]]


class Retrievers:
    """同一批文件的三種檢索器。每個 search 方法都回傳前 k 名的 doc_id list。"""

    def __init__(self, docs: list[dict], embed: EmbedFn) -> None:
        """
        Args:
            docs: 文件，每篇要有 id、title、text。
            embed: 把一批文字轉成向量的函式。實際執行用 Embedder，測試用假的。
        """
        self.ids = [d["id"] for d in docs]
        self.embed = embed
        self.bm25 = BM25([doc_tokens(d) for d in docs])
        self.dense = DenseIndex(embed([doc_text(d) for d in docs]))

    def bm25_search(self, query: str, k: int = 5) -> list[str]:
        return [self.ids[i] for i, _ in self.bm25.search(tokenize(query), k)]

    def dense_search(self, query: str, k: int = 5) -> list[str]:
        query_vec = self.embed([query])[0]
        return [self.ids[i] for i, _ in self.dense.search(query_vec, k)]

    def hybrid_search(self, query: str, k: int = 5, n_candidates: int = 20) -> list[str]:
        """TODO：混合檢索。回傳 RRF 合併後的前 k 名 doc_id。

        做法：
          1. BM25 和 embedding 各取前 n_candidates 名（不是前 k 名）。
          2. 用 rrf_fuse 合併兩份排名。
          3. 取合併後的前 k 名，只回傳 doc_id。

        想一想：為什麼第 1 步要取 n_candidates 名，而不是直接取 k 名？
        如果某篇文件在 BM25 排第 8、在 embedding 排第 6，各取 5 名會發生什麼事？
        """
        # 候選要比 k 多：兩邊都排中段的文件，RRF 加總後可能擠進前 k 名
        rankings = [
            self.bm25_search(query, n_candidates),
            self.dense_search(query, n_candidates),
        ]
        return [doc_id for doc_id, _ in rrf_fuse(rankings)[:k]]


# ---- 呼叫 embedding API（已完成）--------------------------------------------

# provider 的型別：給 (model, texts)，回傳 (向量 list, 用量)。測試時換成假的。
EmbedProvider = Callable[[str, list[str]], "tuple[list[Vector], Usage]"]


def _openrouter_embed(model: str, texts: list[str]) -> tuple[list[Vector], Usage]:
    """呼叫一次 OpenRouter embeddings API，回傳每段文字的向量和這次的用量。"""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("找不到 OPENROUTER_API_KEY：請先 `cp .env.example .env` 並填入 key。")
    resp = _openrouter_client(key).embeddings.create(model=model, input=texts)
    # 回傳順序不保證和輸入相同，要照 index 排回來。
    vectors = [item.embedding for item in sorted(resp.data, key=lambda item: item.index)]
    if len(vectors) != len(texts):
        raise RuntimeError(f"{model} 送出 {len(texts)} 段文字，卻只拿回 {len(vectors)} 個向量。")
    u = resp.usage
    cost = float(getattr(u, "cost", 0.0) or 0.0)
    return vectors, Usage(u.prompt_tokens, 0, cost)


class Embedder:
    """把文字轉成向量，附磁碟快取、記帳和預算檢查（和 common.lm.LM 共用同一本帳）。

        embed = Embedder()
        vectors = embed(["refund policy", "get my money back"])
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        cache_dir: str | Path | None = None,
        budget_usd: float | None = None,
        provider: EmbedProvider | None = None,
    ) -> None:
        self.model = model or os.environ.get("LABS_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.provider = provider or _openrouter_embed
        root = Path(cache_dir) if cache_dir else LABS_ROOT / ".lm_cache"
        self.cache_dir = root / "embeddings"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # 借用 LM 的帳本與預算檢查，embedding 和聊天模型的花費才會算在一起。
        self._ledger = LM(cache_dir=root, budget_usd=budget_usd)

    def __call__(self, texts: list[str]) -> list[Vector]:
        keys = [self._cache_key(t) for t in texts]
        cached = {k: v for k in set(keys) if (v := self._cache_get(k)) is not None}
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in cached))
        if missing:
            self._ledger._check_budget()
            vectors, usage = self.provider(self.model, missing)
            for text, vec in zip(missing, vectors):
                key = self._cache_key(text)
                self._cache_put(key, vec)
                cached[key] = vec
            self._record(usage, n_texts=len(missing))
        return [cached[k] for k in keys]

    def _cache_key(self, text: str) -> str:
        blob = json.dumps({"model": self.model, "text": text}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Vector | None:
        try:
            return json.loads((self.cache_dir / f"{key}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def _cache_put(self, key: str, vec: Vector) -> None:
        path = self.cache_dir / f"{key}.json"
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(vec), encoding="utf-8")
        os.replace(tmp, path)

    def _record(self, usage: Usage, n_texts: int) -> None:
        record = {
            "model": self.model,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cost_usd": usage.cost_usd,
            "key": f"embeddings:{n_texts}",
            "timestamp": datetime.now(UTC).isoformat(),
        }
        with self._ledger.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---- 執行評估（已完成）------------------------------------------------------

METHODS = ("bm25", "dense", "hybrid")


def evaluate(k: int = 5) -> None:
    docs, queries = load_data()
    embedder = Embedder()
    retrievers = Retrievers(docs, embedder)
    search = {
        "bm25": retrievers.bm25_search,
        "dense": retrievers.dense_search,
        "hybrid": retrievers.hybrid_search,
    }

    # scores[method][kind] = [(recall, rr), ...]
    scores: dict[str, dict[str, list[tuple[float, float]]]] = {m: {} for m in METHODS}
    print(f"{'id':4} {'kind':10} " + " ".join(f"{m:>6}" for m in METHODS) + f"   （R@{k}）  query")
    for q in queries:
        relevant = set(q["relevant"])
        row = []
        for m in METHODS:
            hits = search[m](q["query"], k)
            r, rr = recall_at_k(hits, relevant, k), reciprocal_rank(hits, relevant)
            scores[m].setdefault(q["kind"], []).append((r, rr))
            row.append(f"{r:6.2f}")
        print(f"{q['id']:4} {q['kind']:10} " + " ".join(row) + f"            {q['query']}")

    print()
    kinds = sorted({q["kind"] for q in queries})
    print(f"{'':8} " + "".join(f"{kind + ' R@' + str(k):>16}{'MRR':>6}" for kind in [*kinds, "全部"]))
    for m in METHODS:
        cells = []
        for kind in [*kinds, "全部"]:
            pairs = scores[m].get(kind) or [p for ps in scores[m].values() for p in ps]
            recall = sum(r for r, _ in pairs) / len(pairs)
            mrr = sum(rr for _, rr in pairs) / len(pairs)
            cells.append(f"{recall:16.2f}{mrr:6.2f}")
        print(f"{m:8} " + "".join(cells))
    print(f"\nembedding 模型：{embedder.model}　累計花費 ${embedder._ledger.total_cost():.6f}")


def show(query: str, k: int = 5) -> None:
    """印出單一 query 在三種檢索器的前 k 名，方便逐題研究。"""
    docs, _ = load_data()
    titles = {d["id"]: d["title"] for d in docs}
    retrievers = Retrievers(docs, Embedder())
    for name, fn in [("bm25", retrievers.bm25_search), ("dense", retrievers.dense_search),
                     ("hybrid", retrievers.hybrid_search)]:
        hits = fn(query, k)
        print(f"{name:7} " + ("　".join(f"{h} {titles[h]}" for h in hits) or "（沒有結果）"))


def main() -> None:
    parser = argparse.ArgumentParser(description="練習 1-2：混合檢索 + RRF")
    parser.add_argument("--query", help="只看這一個 query 在三種檢索器的結果")
    parser.add_argument("-k", type=int, default=5, help="取前幾名（預設 5）")
    args = parser.parse_args()
    show(args.query, args.k) if args.query else evaluate(args.k)


if __name__ == "__main__":
    main()
