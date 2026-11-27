"""練習 1-1 的測試（不花錢、不用網路）。

    uv run pytest stage1_rag

建議照檔案順序一個一個做到綠燈：tokenize → idf → term_score → 評估指標。
"""

import math

import pytest

from stage1_rag.bm25 import BM25, load_data, recall_at_k, reciprocal_rank, tokenize

# ---- tokenize ----------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("How do I fix Error E-1042?", ["fix", "error", "e-1042"]),
    ("Turn on two-factor authentication", ["turn", "two-factor", "authentication"]),
    ("Press Ctrl+K", ["press", "ctrl", "k"]),
    ("Settings > Account", ["settings", "account"]),
    ("Devices, device!", ["devices", "device"]),
    ("Free plan: 100 MB", ["free", "plan", "100", "mb"]),
    ("- dash -at the edges-", ["dash", "edges"]),
    ("", []),
])
def test_tokenize(text, expected):
    assert tokenize(text) == expected


# ---- BM25 --------------------------------------------------------------------
# 小語料：3 篇，長度 3、2、4，avgdl = 3。
#   df：apple 1、banana 2、cherry 2、date 1
CORPUS = [
    ["apple", "banana", "apple"],
    ["banana", "cherry"],
    ["cherry", "cherry", "cherry", "date"],
]


@pytest.fixture
def index():
    return BM25(CORPUS)


def test_idf_values(index):
    assert index.idf("apple") == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert index.idf("banana") == pytest.approx(math.log(1 + 1.5 / 2.5))


def test_idf_rare_terms_weigh_more(index):
    # 沒出現過 > 只在 1 篇 > 在 2 篇
    assert index.idf("zebra") > index.idf("apple") > index.idf("banana") > 0


def test_term_score_value(index):
    # apple 在第 0 篇：tf=2，|d|=3=avgdl → 分母 = 2 + 1.5 × 1 = 3.5
    expected = index.idf("apple") * 2 * 2.5 / 3.5
    assert index.term_score("apple", 0) == pytest.approx(expected)


def test_term_score_zero_when_term_absent(index):
    assert index.term_score("apple", 1) == 0.0
    assert index.term_score("zebra", 0) == 0.0


def test_tf_saturates():
    # 同樣長度的文件，詞出現越多次分數越高，但增加的幅度越來越小，而且有上限。
    corpus = [["x"] * n + ["pad"] * (10 - n) for n in range(1, 11)] + [["other"] * 10]
    bm = BM25(corpus)
    scores = [bm.term_score("x", i) for i in range(10)]
    gains = [b - a for a, b in zip(scores, scores[1:])]
    assert all(g > 0 for g in gains)
    assert all(later < earlier for earlier, later in zip(gains, gains[1:]))
    assert max(scores) < bm.idf("x") * (bm.k1 + 1)


def test_longer_document_scores_lower():
    corpus = [["x", "y"], ["x", "y", "y", "y", "y", "y"], ["z"]]
    bm = BM25(corpus)
    assert bm.term_score("x", 0) > bm.term_score("x", 1)


def test_b_zero_ignores_length():
    corpus = [["x", "y"], ["x", "y", "y", "y", "y", "y"], ["z"]]
    bm = BM25(corpus, b=0.0)
    assert bm.term_score("x", 0) == pytest.approx(bm.term_score("x", 1))


def test_k1_zero_only_checks_presence(index):
    bm = BM25(CORPUS, k1=0.0)
    assert bm.term_score("cherry", 2) == pytest.approx(bm.idf("cherry"))
    assert bm.term_score("cherry", 1) == pytest.approx(bm.idf("cherry"))


def test_search_ranks_by_score(index):
    assert [i for i, _ in index.search(["cherry"])] == [2, 1]
    assert [i for i, _ in index.search(["apple", "date"])] == [0, 2]
    assert index.search(["zebra"]) == []


# ---- 評估指標 ----------------------------------------------------------------


def test_recall_at_k():
    assert recall_at_k(["d3", "d1", "d2"], {"d1", "d9"}, k=2) == pytest.approx(0.5)
    assert recall_at_k(["d3", "d1", "d2"], {"d2"}, k=2) == 0.0
    assert recall_at_k(["d1", "d9"], {"d1", "d9"}, k=5) == 1.0
    assert recall_at_k([], {"d1"}, k=5) == 0.0


def test_recall_at_k_rejects_empty_relevant():
    with pytest.raises(ValueError):
        recall_at_k(["d1"], set(), k=5)


def test_reciprocal_rank():
    assert reciprocal_rank(["d5", "d3", "d1"], {"d1"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["d1", "d3"], {"d3", "d1"}) == 1.0
    assert reciprocal_rank(["d5", "d3"], {"d1"}) == 0.0
    assert reciprocal_rank([], {"d1"}) == 0.0


# ---- 資料 --------------------------------------------------------------------


def test_data_is_consistent():
    docs, queries = load_data()
    doc_ids = {d["id"] for d in docs}
    assert len(docs) == 30 and len(doc_ids) == 30
    assert len(queries) == 20
    for q in queries:
        assert q["relevant"], q["id"]
        assert set(q["relevant"]) <= doc_ids, q["id"]
        assert q["kind"] in {"keyword", "paraphrase"}
