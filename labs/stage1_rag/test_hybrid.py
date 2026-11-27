"""練習 1-2 的測試（用假的 embedding，不花錢、不用網路）。

    uv run pytest stage1_rag/test_hybrid.py

建議照檔案順序一個一個做到綠燈：cosine_similarity → DenseIndex.search → rrf_fuse → hybrid_search。
最後的 Embedder 測試檢查快取和記帳（已實作，應該一開始就是綠燈）。
"""

import json
import math

import pytest

from common.lm import BudgetExceeded, Usage
from stage1_rag.bm25 import tokenize
from stage1_rag.hybrid import DenseIndex, Embedder, Retrievers, cosine_similarity, rrf_fuse

# ---- cosine_similarity ---------------------------------------------------------


def test_cosine_values():
    assert cosine_similarity([1, 0], [1, 1]) == pytest.approx(1 / math.sqrt(2))
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)


def test_cosine_ignores_length():
    assert cosine_similarity([3, 4], [6, 8]) == pytest.approx(1.0)
    assert cosine_similarity([1, 2], [5, 1]) == pytest.approx(cosine_similarity([3, 6], [5, 1]))


def test_cosine_rejects_bad_input():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 1])


# ---- DenseIndex.search ---------------------------------------------------------


def test_dense_search_ranks_by_cosine():
    index = DenseIndex([[1, 0], [0, 1], [1, 1], [-1, 0]])
    results = index.search([1, 0], k=4)
    assert [i for i, _ in results] == [0, 2, 1, 3]
    assert [s for _, s in results] == pytest.approx([1.0, 1 / math.sqrt(2), 0.0, -1.0])


def test_dense_search_top_k_and_ties():
    index = DenseIndex([[1, 0], [0, 1], [1, 1], [-1, 0]])
    assert [i for i, _ in index.search([1, 0], k=2)] == [0, 2]
    tied = DenseIndex([[0, 1], [2, 0], [1, 0]])
    assert [i for i, _ in tied.search([1, 0], k=3)] == [1, 2, 0]


# ---- rrf_fuse ------------------------------------------------------------------


def test_rrf_docstring_example():
    fused = rrf_fuse([["d1", "d2"], ["d2", "d3"]])
    assert [d for d, _ in fused] == ["d2", "d1", "d3"]
    assert [s for _, s in fused] == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])


def test_rrf_single_ranking_keeps_order():
    fused = rrf_fuse([["d5", "d1", "d9"]], k=10)
    assert fused == [("d5", pytest.approx(1 / 11)), ("d1", pytest.approx(1 / 12)),
                     ("d9", pytest.approx(1 / 13))]


def test_rrf_rewards_agreement_over_one_top_spot():
    # d7 在兩份排名都是第 3 名，d1、d2 各只在一份排名拿第 1。
    fused = rrf_fuse([["d1", "d4", "d7"], ["d2", "d5", "d7"]])
    assert fused[0][0] == "d7"


def test_rrf_ties_break_by_id_and_empty_input():
    assert [d for d, _ in rrf_fuse([["d10"], ["d03"]])] == ["d03", "d10"]
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


# ---- Retrievers.hybrid_search -------------------------------------------------
# 假的 embedding：每個維度代表一個「概念」，意思相近的字落在同一個維度。
# 這就是真正 embedding 模型做的事（只是它的維度是學出來的，有上千個）。
CONCEPTS = {
    "refund": 0, "money": 0, "back": 0, "charged": 0,
    "password": 1, "login": 1, "forgot": 1,
    "dark": 2, "theme": 2, "appearance": 2, "night": 2,
    "export": 3, "pdf": 3, "download": 3,
}


def fake_embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vec = [0.0] * 4 + [0.1]  # 最後一維是固定的小值，避免零向量
        for token in tokenize(text):
            if token in CONCEPTS:
                vec[CONCEPTS[token]] += 1.0
        vectors.append(vec)
    return vectors


DOCS = [
    {"id": "a1", "title": "Refund policy", "text": "Request a refund within 14 days."},
    {"id": "a2", "title": "Reset your password", "text": "Open settings and reset the password."},
    {"id": "a3", "title": "Dark appearance", "text": "Switch the theme to dark appearance."},
    {"id": "a4", "title": "Export notes", "text": "Export notes as PDF."},
    {"id": "a5", "title": "Error E-1042", "text": "Sign out and sign in again."},
]


@pytest.fixture
def retrievers():
    return Retrievers(DOCS, fake_embed)


def test_paraphrase_bm25_misses_dense_finds(retrievers):
    # 前提檢查（已完成的部分 + 你的 DenseIndex.search）：用字不同，BM25 找不到，embedding 找得到。
    assert retrievers.bm25_search("get my money back") == []
    assert retrievers.dense_search("get my money back", k=1) == ["a1"]


def test_hybrid_finds_paraphrase(retrievers):
    assert retrievers.hybrid_search("get my money back", k=1) == ["a1"]


def test_hybrid_keeps_exact_keyword(retrievers):
    # 錯誤代碼對假 embedding 沒有意義，但 BM25 一定找得到；混合後要保住它。
    assert retrievers.hybrid_search("E-1042", k=1) == ["a5"]


def test_hybrid_uses_n_candidates_from_each_retriever(retrievers):
    bm25_ranking = ["d1", "d2", "d3", "d9"]
    dense_ranking = ["d4", "d5", "d9", "d6"]
    asked = []

    def stub(ranking):
        def search(query, k=5):
            asked.append(k)
            return ranking[:k]
        return search

    retrievers.bm25_search = stub(bm25_ranking)
    retrievers.dense_search = stub(dense_ranking)
    # d9 在兩份排名都是第 3、4 名，RRF 會把它排第 1，前提是候選夠多、看得到它。
    assert retrievers.hybrid_search("q", k=2, n_candidates=10) == ["d9", "d1"]
    assert asked == [10, 10]


# ---- Embedder（已實作）---------------------------------------------------------


class FakeProvider:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, model, texts):
        self.calls.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts], Usage(len(texts) * 3, 0, 0.001)


def test_embedder_caches_and_deduplicates(tmp_path):
    provider = FakeProvider()
    embed = Embedder("fake-model", cache_dir=tmp_path, provider=provider)
    assert embed(["ab", "abc", "ab"]) == [[2.0, 1.0], [3.0, 1.0], [2.0, 1.0]]
    assert provider.calls == [["ab", "abc"]]  # 重複的字只送一次
    assert embed(["abc", "abcd"]) == [[3.0, 1.0], [4.0, 1.0]]
    assert provider.calls[1] == ["abcd"]  # 已快取的不再送
    # 換一個 Embedder 物件，快取還在磁碟上
    again = Embedder("fake-model", cache_dir=tmp_path, provider=provider)
    again(["ab", "abc", "abcd"])
    assert len(provider.calls) == 2


def test_embedder_records_cost_in_shared_ledger(tmp_path):
    embed = Embedder("fake-model", cache_dir=tmp_path, provider=FakeProvider())
    embed(["x", "y"])
    records = [json.loads(line) for line in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["model"] == "fake-model"
    assert records[0]["cost_usd"] == pytest.approx(0.001)


def test_embedder_respects_budget(tmp_path):
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"cost_usd": 1.0}) + "\n")
    provider = FakeProvider()
    embed = Embedder("fake-model", cache_dir=tmp_path, budget_usd=0.5, provider=provider)
    with pytest.raises(BudgetExceeded):
        embed(["x"])
    assert provider.calls == []
